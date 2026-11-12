"""HTTP routes and the WebSocket hub.

Every page connects to /ws?role=<projector|setup>. Pages send input; the hub
validates it and broadcasts the result to all pages, so what the projector
shows (cursor, test pattern, calibration target) is always drawn from server
state.
"""

import asyncio
import dataclasses
import json
import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib.resources import files
from itertools import count
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shadowdesk.calendar_feed import CalendarError, CalendarFeed, check_color, check_url, fetch_url
from shadowdesk.calibration import (
    MARKER_NAMES,
    CalibrationError,
    compute_calibration,
    find_markers,
    load_calibration,
    marker_points,
    marker_radius,
    save_calibration,
)
from shadowdesk.airtouch import GESTURES, AirTouch
from shadowdesk.assistant import Assistant, AssistantError, Tool, ToolError
from shadowdesk.camera import LOCK_PRESET, CameraError, CameraManager, camera_names
from shadowdesk.google_calendar import GoogleCalendar, GoogleError, http_json
from shadowdesk.media import NowPlaying
from shadowdesk.weather import WeatherError, WeatherFeed, geocode
from shadowdesk.weather import fetch_json as weather_fetch_json
from shadowdesk.actions import ActionError, DeskControl, DryRunInput, WindowsInput, describe, perform, set_master_volume
from shadowdesk.pointer import PointerEvent, ZoneTrigger, parse_sim_pointer
from shadowdesk.screen import ScreenCapture, list_screens, mss_grabber, pick_projector_screen
from shadowdesk.shadow import LIGHT_LEVELS, LightModel
from shadowdesk.tracking import ShadowTracker, TrackingError
from shadowdesk.settings import load_settings, update_settings
from shadowdesk.zones import (
    ACTION_TYPES,
    DEFAULT_SCENE,
    MEDIA_KEYS,
    WIDGET_OPTIONS,
    Scene,
    ZoneError,
    check_scene_name,
    list_scenes,
    load_scene,
    media_controls,
    parse_scene,
    save_scene,
    scene_path,
    validate_action,
)

log = logging.getLogger(__name__)

STATIC_DIR = files("shadowdesk") / "static"

DEFAULT_PROJECTOR_SIZE = (1920, 1080)
DEFAULT_DATA_DIR = Path("data")

# Test patterns the projector page can draw. "live" is the normal view;
# "corners" shows the calibration markers.
PATTERNS = ("live", "white", "black", "grid", "corners", "colorbars")
# Solid colours shown while measuring the projector light; not offered as buttons.
LIGHT_PATTERNS = tuple(f"light-{name}" for name in LIGHT_LEVELS)
LIGHT_COLOURS = {name: "#{:02x}{:02x}{:02x}".format(r, g, b) for name, (b, g, r) in LIGHT_LEVELS.items()}
ROLES = ("projector", "setup")
DETECTION_SCALE = 0.25
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def host_name(host_header: str) -> str:
    """"127.0.0.1:8000" -> "127.0.0.1"; "[::1]:8000" -> "[::1]"."""
    if host_header.startswith("["):
        return host_header.split("]")[0] + "]"
    return host_header.rsplit(":", 1)[0]


def request_allowed(host: str | None, origin: str | None, allowed_hosts: tuple[str, ...]) -> bool:
    """Only ShadowDesk's own pages may drive it.

    Desk elements can press keys and open programs, so another website open in
    the same browser must not be able to reach this server: the Host must be
    one of ours (stops DNS rebinding) and, when the browser says which page a
    request comes from (Origin), that page must be ours too.
    """
    if not host or host_name(host) not in allowed_hosts:
        return False
    return origin is None or origin == f"http://{host}"


@dataclass
class Client:
    id: int
    role: str
    display: dict[str, Any] | None = None


@dataclass
class Hub:
    """Tracks connected pages and fans out messages to them."""

    clients: dict[WebSocket, Client] = field(default_factory=dict)
    last_pointer: PointerEvent | None = None
    pattern: str = "live"

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.pop(ws, None)

    def displays_message(self) -> dict[str, Any]:
        projectors = [
            {"id": c.id, **(c.display or {})} for c in self.clients.values() if c.role == "projector"
        ]
        return {"type": "displays", "projectors": projectors}


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ValueError(f"'{name}' must be a number, got {value!r}")
    return float(value)


def parse_display_info(msg: dict[str, Any]) -> dict[str, Any]:
    """Validate what a projector page reports about its window and screen."""
    info: dict[str, Any] = {}
    for key in ("window", "screen"):
        box = msg.get(key)
        if not isinstance(box, dict):
            raise ValueError(f"'{key}' must be an object with width and height")
        info[key] = {"width": _number(box.get("width"), f"{key}.width"),
                     "height": _number(box.get("height"), f"{key}.height")}
    info["dpr"] = _number(msg.get("dpr"), "dpr")
    fullscreen = msg.get("fullscreen")
    if not isinstance(fullscreen, bool):
        raise ValueError("'fullscreen' must be a boolean")
    info["fullscreen"] = fullscreen
    return info


def mjpeg_response(
    request: Request, latest_id: Callable[[], int], render: Callable[[], tuple[int, bytes | None]]
) -> StreamingResponse:
    """Stream JPEG frames to an <img> tag, one per new frame id."""

    async def frames():
        last = 0
        while not await request.is_disconnected():
            if latest_id() == last:
                await asyncio.sleep(0.01)
                continue
            frame_id, data = await asyncio.to_thread(render)
            last = frame_id
            if data is None:
                await asyncio.sleep(0.01)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


class CameraOpen(BaseModel):
    index: int = Field(ge=0, le=63)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)


class CalibrationPoints(BaseModel):
    camera_points: list[tuple[float, float]]


class Point(BaseModel):
    x: float
    y: float


class SceneRequest(BaseModel):
    name: str
    copy_current: bool = False


class ModeRequest(BaseModel):
    mode: str
    screen: int | None = None


def load_light(path: Path, size: tuple[int, int]) -> LightModel | None:
    """The saved light model, None if there is none or it's for another projector size."""
    if not path.exists():
        return None
    try:
        model = LightModel.from_bytes(path.read_bytes())
    except Exception as exc:
        raise CalibrationError(f"{path} is not a valid light measurement ({exc}); delete it and measure again") from exc
    if model.size != size:
        log.warning("%s was measured for another projector size: measure the light again", path)
        return None
    return model


def create_app(
    projector_size: tuple[int, int] = DEFAULT_PROJECTOR_SIZE,
    camera: CameraManager | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    screen_lister: Callable[[], list[dict[str, Any]]] = list_screens,
    grabber_factory: Callable[[int], Callable] = mss_grabber,
    dry_run: bool = False,
    input_factory: Callable[[], Any] | None = None,
    calendar_fetch: Callable[[str], bytes] = fetch_url,
    google_http: Callable[..., dict[str, Any]] = http_json,
    media_reader: Callable[[], Any] | None = None,
    weather_fetch: Callable[[str], Any] = weather_fetch_json,
    allowed_hosts: tuple[str, ...] = LOCAL_HOSTS,
    assistant_client: Callable[[], Any] | None = None,
    airtouch_source: Callable[..., Any] | None = None,
) -> FastAPI:
    width, height = projector_size
    if width <= 0 or height <= 0:
        raise ValueError(f"projector size must be positive, got {width}x{height}")
    camera = camera or CameraManager()
    calibration_path = data_dir / "calibration.json"
    calibration = load_calibration(calibration_path)  # raises CalibrationError if the file is broken
    if calibration is not None and calibration.projector_size != projector_size:
        log.warning(
            "calibration.json was made for a %dx%d projector, not %dx%d: recalibrate",
            *calibration.projector_size, width, height,
        )
        calibration = None
    markers = marker_points(width, height)

    hub = Hub()
    ids = count(1)
    state: dict[str, Any] = {"calibration": calibration, "loop": None}

    def emit_pointer(event: PointerEvent) -> None:
        """Called from the tracker thread; hands the event to the event loop."""
        loop = state["loop"]
        if loop is None:
            return

        loop.call_soon_threadsafe(lambda: loop.create_task(on_pointer(event)))

    # ---- elements on the desk ----

    # Several scenes (layouts), one active. Each is data/scenes/<name>.json;
    # the active one is remembered in data/settings.json.
    scenes_dir = data_dir / "scenes"
    settings_path = data_dir / "settings.json"
    try:
        active = check_scene_name(load_settings(settings_path).get("scene", DEFAULT_SCENE))
    except ZoneError as exc:
        raise ZoneError(f"{settings_path}: {exc}") from exc
    cur: dict[str, Any] = {"name": active, "scene": load_scene(scene_path(scenes_dir, active), projector_size)}
    # One trigger per pointer source (the mouse, each hand), so they don't fight.
    triggers: dict[str, ZoneTrigger] = {}
    pressed_by: dict[str, bool] = {}            # source -> left button held last time
    grabs: dict[str, dict[str, Any]] = {}       # source -> element being dragged by its grip
    fired_log: list[dict[str, Any]] = []

    def trigger_for(source: str) -> ZoneTrigger:
        trig = triggers.get(source)
        if trig is None:
            trig = triggers[source] = ZoneTrigger(hold=cur["scene"].hold)
            trig.set_zones(cur["scene"].pressable())
        return trig

    for src in ("sim", "shadow", "shadow2"):
        trigger_for(src)

    def zone_at(x: float, y: float) -> Any:
        for zone in reversed(cur["scene"].pressable()):  # last drawn is on top
            if zone.contains(x, y):
                return zone
        return None

    def scene_names() -> list[str]:
        names = list_scenes(scenes_dir)
        if cur["name"] not in names:  # a new scene that has no elements saved yet
            names = sorted(names + [cur["name"]], key=str.lower)
        return names

    def find_scene(name: str) -> str | None:
        """The existing scene with this name, ignoring case (file names on Windows do)."""
        return next((n for n in scene_names() if n.lower() == name.lower()), None)

    async def show_scene(name: str, scene: Scene) -> None:
        """Make `scene` the one on the desk."""
        cur.update(name=name, scene=scene)
        for trig in triggers.values():
            for kind, zone in trig.set_zones(scene.pressable(), scene.hold):
                await hub.broadcast({"type": "zone", "id": zone.id, "state": kind})
        tracker.set_view((hub.pattern, name))
        await hub.broadcast(scene_message())

    async def switch_scene(name: str) -> None:
        found = find_scene(check_scene_name(name))
        if found is None:
            raise ZoneError(f"there is no scene {name!r}")
        await show_scene(found, load_scene(scene_path(scenes_dir, found), projector_size))
        update_settings(settings_path, scene=found)

    async def run_action(entry_id: str, label: str, action: dict[str, Any], source: str) -> tuple[bool, str]:
        """Do an action (a press, a swipe...), note it in Recent presses, and say how it went."""
        try:
            if action["type"] == "scene":
                # Changes ShadowDesk, not the computer, so it happens in dry run too.
                await switch_scene(action["scene"])
                result = f"switched to scene {cur['name']}"
            else:
                result = await asyncio.to_thread(perform, action, dry_run)
            ok = True
        except (ActionError, ZoneError, OSError) as exc:
            result, ok = str(exc), False
            log.warning("%s failed: %s", entry_id, exc)
        fired_log.append({"id": entry_id, "label": label, "result": result, "ok": ok,
                          "source": source, "time": time.time()})
        del fired_log[:-20]
        return ok, result

    async def fire(zone, source: str) -> None:
        if zone.widget == "assistant":  # the projector page listens with its microphone
            await hub.broadcast({"type": "assistant", "state": "listening"})
            return
        if zone.widget == "timer":
            await hub.broadcast({"type": "timer", **timer_toggle(zone)})
            return
        if zone.action is None:
            return  # a widget that only shows something
        ok, result = await run_action(zone.id, zone.label, zone.action, source)
        await hub.broadcast({"type": "zone", "id": zone.id, "state": "fired", "ok": ok, "result": result})

    sliding: dict[str, str] = {}                     # source -> volume slider it is dragging
    volume_sent: dict[str, tuple[float, float]] = {}  # source -> when and what level it last set

    async def set_volume_from(zone, x: float, src: str, final: bool = False) -> None:
        """A fingertip at x on a volume slider: set the system volume (at most ~12 times a second)."""
        level = round(zone.slider_level(x), 2)
        now = time.monotonic()
        last = volume_sent.get(src)
        if last is not None and (last[1] == level or (not final and now - last[0] < 0.08)):
            return
        volume_sent[src] = (now, level)
        try:
            await asyncio.to_thread(set_master_volume, level, dry_run)
        except ActionError as exc:
            log.warning("volume slider %s failed: %s", zone.id, exc)
            return
        await hub.broadcast({"type": "volume", "level": level})

    async def move_grabbed(grab: dict[str, Any], x: float, y: float) -> None:
        """Drag an element by its grip: follow the pointer, snapped to 10 px."""
        scene = cur["scene"]
        zone = next((z for z in scene.zones if z.id == grab["id"]), None)
        if zone is None:
            return
        nx = min(max(round((x - grab["dx"]) / 10) * 10, 0), width - zone.w)
        ny = min(max(round((y - grab["dy"]) / 10) * 10, 0), height - zone.h)
        if (nx, ny) == (zone.x, zone.y):
            return
        moved = dataclasses.replace(zone, x=float(nx), y=float(ny))
        scene.zones = [moved if z.id == zone.id else z for z in scene.zones]
        for trig in triggers.values():
            trig.set_zones(scene.pressable())
        await hub.broadcast({"type": "zone_move", "id": zone.id, "x": nx, "y": ny})

    async def drop(source: str) -> None:
        """Let go of a dragged element: save where it landed."""
        grab = grabs.pop(source)
        save_scene(cur["scene"], scene_path(scenes_dir, cur["name"]))
        await hub.broadcast({"type": "zone", "id": grab["id"], "state": "drop"})
        await hub.broadcast(scene_message())
        # The projected picture changed under the camera: photograph it again.
        tracker.forget_references("an element moved", current_only=True)

    # Hands working the computer's mouse and windows (apps mode, when switched on).
    desk = DeskControl(DryRunInput if dry_run else (input_factory or WindowsInput))

    async def on_pointer(event: PointerEvent) -> None:
        """Every pointer position: show it, then see what it presses or drags.

        A pinch (or mouse button) on an element's corner grip picks it up and
        drags it; on the rest of the element it presses it ("pinch" scenes).
        Resting on an element presses it in "touch" scenes.
        """
        hub.last_pointer = event
        await hub.broadcast(event.to_message())
        if desk.enabled:
            try:
                desk.handle(event)
            except ActionError as exc:
                desk.disable()
                await hub.broadcast({"type": "error", "error": f"window control stopped: {exc}"})
        src, now, scene = event.source, time.monotonic(), cur["scene"]
        if src.startswith("shadow") and tracker.mode == "screen":
            return  # apps cover the desk elements: hands must not press what can't be seen
        trig = trigger_for(src)
        down = event.visible and event.pressed
        was_down = pressed_by.get(src, False)
        pressed_by[src] = down

        if src in grabs:
            if down:
                await move_grabbed(grabs[src], event.x, event.y)
            else:
                await drop(src)
            return

        if src in sliding:  # dragging a volume slider: follows the pointer, even past the ends of the track
            slider = next((z for z in scene.zones if z.id == sliding[src]), None)
            if down and slider is not None:
                await set_volume_from(slider, event.x, src)
                return
            sliding.pop(src)
            volume_sent.pop(src, None)
            if slider is not None and event.visible:
                await set_volume_from(slider, event.x, src, final=True)

        if down and not was_down:
            zone = zone_at(event.x, event.y)
            if zone is not None and zone.in_grip(event.x, event.y):
                grabs[src] = {"id": zone.id, "dx": event.x - zone.x, "dy": event.y - zone.y}
                await hub.broadcast({"type": "zone", "id": zone.id, "state": "grab"})
                return
            if zone is not None and zone.widget == "volume":
                sliding[src] = zone.id
                await set_volume_from(zone, event.x, src)
                return
            if zone is not None and scene.press == "pinch":
                trig.mark_fired(zone, now)
                asyncio.get_running_loop().create_task(fire(zone, src))

        # Hover feedback in both modes; resting presses only in touch mode, and
        # never while the button is held.
        touch = scene.press == "touch"
        for kind, zone in trig.update(now, event.x, event.y, event.visible and not down):
            if kind == "fire":
                if touch and zone.widget == "volume":  # resting a fingertip on the track sets that level
                    asyncio.get_running_loop().create_task(set_volume_from(zone, event.x, src, final=True))
                elif touch:
                    asyncio.get_running_loop().create_task(fire(zone, src))
            else:
                await hub.broadcast({"type": "zone", "id": zone.id, "state": kind,
                                     "hold": trig.hold if touch else None})

    # ---- airtouch: swipes seen by the computer's webcam ----

    def airtouch_config() -> dict[str, Any]:
        saved = load_settings(settings_path).get("airtouch") or {}
        return {"enabled": bool(saved.get("enabled", False)), "camera": int(saved.get("camera", 1)),
                "bindings": {g: a for g, a in (saved.get("bindings") or {}).items() if g in GESTURES and a}}

    async def on_swipe(gesture: str) -> None:
        action = airtouch_config()["bindings"].get(gesture)
        message: dict[str, Any] = {"type": "airtouch", "gesture": gesture, "ok": None}
        if action is not None:
            message["ok"], message["result"] = await run_action(f"airtouch-{gesture}", GESTURES[gesture], action, "airtouch")
        await hub.broadcast(message)

    def swipe_from_thread(gesture: str) -> None:
        loop = state["loop"]
        if loop is not None:
            loop.call_soon_threadsafe(lambda: loop.create_task(on_swipe(gesture)))

    airtouch = AirTouch(swipe_from_thread, **({"source_factory": airtouch_source} if airtouch_source else {}))

    def apply_airtouch() -> None:
        cfg = airtouch_config()
        if cfg["enabled"]:
            airtouch.start(cfg["camera"])
        else:
            airtouch.stop()

    def airtouch_view() -> dict[str, Any]:
        return {**airtouch.status(), **airtouch_config(), "gestures": GESTURES}  # the saved camera wins

    # ---- live content for widgets: calendar and now playing ----

    def broadcast_soon(message: dict[str, Any]) -> None:
        """From a background thread: send to every page on the event loop."""
        loop = state["loop"]
        if loop is not None:
            loop.call_soon_threadsafe(lambda: loop.create_task(hub.broadcast(message)))

    google = GoogleCalendar(data_dir, http=google_http)
    calendar = CalendarFeed(lambda: load_settings(settings_path).get("calendar_url"),
                            lambda st: broadcast_soon({"type": "calendar", **st}), fetch=calendar_fetch,
                            google=google, get_color=lambda: load_settings(settings_path).get("calendar_color"))
    now_playing = NowPlaying(lambda info: broadcast_soon({"type": "now_playing", "playing": info}),
                             reader=media_reader)

    weather = WeatherFeed(lambda: load_settings(settings_path).get("weather_place"),
                          lambda st: broadcast_soon({"type": "weather", **st}), fetch=weather_fetch)

    # ---- Son, the voice assistant: the only things it may read or do ----

    async def tool_weather(_: dict[str, Any]) -> Any:
        st = weather.status()
        if not st["configured"]:
            raise ToolError("no place is set for the weather; the owner sets one on the Elements page")
        return st

    async def tool_calendar(_: dict[str, Any]) -> Any:
        st = calendar.status()
        if not st["connected"]:
            raise ToolError("no calendar is connected; the owner connects one on the Elements page")
        keep = ("title", "start", "end", "all_day", "location")
        return {"error": st["error"], "events": [{k: e.get(k) for k in keep} for e in st["events"]]}

    async def tool_now_playing(_: dict[str, Any]) -> Any:
        return now_playing.status()["playing"] or "nothing is playing"

    async def tool_media(args: dict[str, Any]) -> Any:
        try:
            return await asyncio.to_thread(perform, {"type": "media", "key": args["key"]}, dry_run)
        except (ActionError, ZoneError) as exc:
            raise ToolError(str(exc)) from exc

    async def tool_scene(args: dict[str, Any]) -> Any:
        try:
            await switch_scene(args["name"])
        except ZoneError as exc:
            raise ToolError(f"{exc}; the scenes are: {', '.join(scene_names())}") from exc
        return f"switched to scene {cur['name']}"

    async def tool_web(args: dict[str, Any]) -> Any:
        return await assistant.search_web(args["question"])

    async def tool_open_website(args: dict[str, Any]) -> Any:
        try:
            return await asyncio.to_thread(perform, {"type": "open_url", "url": args["url"]}, dry_run)
        except (ActionError, ZoneError) as exc:
            raise ToolError(str(exc)) from exc

    def pressable_elements() -> list[Any]:
        """The current scene's elements that do something (not Son himself)."""
        return [z for z in cur["scene"].zones if z.action is not None and z.widget != "assistant"]

    def element_name(zone: Any) -> str:
        return zone.label or zone.id

    async def tool_elements(_: dict[str, Any]) -> Any:
        return [{"name": element_name(z), "does": describe(z.action)} for z in pressable_elements()]

    async def tool_press(args: dict[str, Any]) -> Any:
        wanted = " ".join(str(args["name"]).lower().split())
        found = next((z for z in pressable_elements()
                      if wanted in (element_name(z).lower(), z.id.lower())), None)
        if found is None:
            names = ", ".join(element_name(z) for z in pressable_elements()) or "none"
            raise ToolError(f"no element called {args['name']!r}; the elements are: {names}")
        await fire(found, "voice")  # exactly as if it were pressed on the wall, dry run included
        entry = fired_log[-1]
        if not entry["ok"]:
            raise ToolError(entry["result"])
        return entry["result"]

    assistant = Assistant({
        "search_web": Tool("Search the web for anything current or that you don't know: news, scores, "
                           "facts, prices, opening hours, how-tos. Returns a short answer with sources.",
                           {"question": {"type": "string"}}, tool_web),
        "open_website": Tool("Open a website in the browser on the computer. Give a full https:// address.",
                             {"url": {"type": "string"}}, tool_open_website),
        "list_elements": Tool("List the buttons on the owner's wall (shortcuts, apps, websites, scenes) "
                              "that press_element can press, and what each does.", {}, tool_elements),
        "press_element": Tool("Press one of the owner's wall buttons by its name, exactly as if they "
                              "pressed it: this is how to run their shortcuts, open their apps or switch "
                              "scenes. Call list_elements first if unsure of the name.",
                              {"name": {"type": "string"}}, tool_press),
        "get_weather": Tool("The weather now and the forecast for the owner's place. Temperatures are °C.",
                            {}, tool_weather),
        "get_calendar": Tool("The owner's calendar events (today and the next few days), times in ISO 8601.",
                             {}, tool_calendar),
        "get_now_playing": Tool("What music or media is playing on the computer, and the volume.",
                                {}, tool_now_playing),
        "press_media_key": Tool("Press a media key on the computer: play or pause, skip, go back, volume, mute. "
                                "Each volume press is one small step.",
                                {"key": {"type": "string", "enum": list(MEDIA_KEYS)}}, tool_media),
        "switch_scene": Tool("Switch the wall to another scene (a saved layout of tiles), by name.",
                             {"name": {"type": "string"}}, tool_scene),
    }, **({"client_factory": assistant_client} if assistant_client else {}))

    def emit_shadow(grid: dict[str, Any]) -> None:
        """From the tracker thread: where the shadows are, for a glass ball on the desk."""
        if hub.pattern == "live" and any(z.widget == "ball" for z in cur["scene"].zones):
            broadcast_soon({"type": "shadow_map", **grid})

    # Stopwatches count up on the server so every page agrees and a reload doesn't lose them.
    # Rings every designated interval (total seconds).
    timers: dict[str, dict[str, Any]] = {}  # zone id -> {"total": int, "left": float, "elapsed": float, "since": float | None}

    def timer_view(zone) -> dict[str, Any]:
        total = int(zone.options.get("minutes", 25)) * 60
        t = timers.get(zone.id)
        if t is None or t["total"] != total:  # new, or its interval was changed in the editor
            t = timers[zone.id] = {"total": total, "left": float(total), "elapsed": 0.0, "since": None}
        elapsed = t["elapsed"] + (time.monotonic() - t["since"]) if t["since"] is not None else t["elapsed"]
        elapsed = max(elapsed, 0.0)
        if total > 0:
            cycle = elapsed % total
            left = total - cycle if cycle > 0 else (total if elapsed == 0 else 0.0)
        else:
            left = 0.0
        return {
            "id": zone.id,
            "total": total,
            "left": round(left, 2),
            "elapsed": round(elapsed, 2),
            "rings": int(elapsed // total) if total > 0 else 0,
            "running": t["since"] is not None,
        }

    def timer_toggle(zone, reset: bool = False) -> dict[str, Any]:
        """Start, pause or resume; reset returns to 0:00."""
        view = timer_view(zone)
        t = timers[zone.id]
        if reset:
            t.update(elapsed=0.0, left=float(t["total"]), since=None)
            return timer_view(zone)
        if view["running"]:
            t.update(elapsed=view["elapsed"], left=view["left"], since=None)
        else:
            t["since"] = time.monotonic()
        return timer_view(zone)

    def scene_message() -> dict[str, Any]:
        return {"type": "scene", "name": cur["name"], **cur["scene"].to_json(),
                "timers": {z.id: timer_view(z) for z in cur["scene"].zones if z.widget == "timer"}}

    detection_size = (round(width * DETECTION_SCALE), round(height * DETECTION_SCALE))
    light_path = data_dir / "light.npz"

    def save_light(model: LightModel) -> None:
        light_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = light_path.with_suffix(".tmp")
        tmp.write_bytes(model.to_bytes())
        os.replace(tmp, light_path)

    tracker = ShadowTracker(
        camera, lambda: state["calibration"], emit_pointer, scale=DETECTION_SCALE,
        light=load_light(light_path, detection_size), save_light=save_light, emit_shadow=emit_shadow,
    )
    tracker.set_view((hub.pattern, cur["name"]))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["loop"] = asyncio.get_running_loop()
        calendar.start()
        now_playing.start()
        weather.start()
        apply_airtouch()
        yield
        await asyncio.to_thread(airtouch.stop)
        calendar.stop()
        now_playing.stop()
        weather.stop()
        state["loop"] = None
        desk.disable()
        await asyncio.to_thread(tracker.stop)
        if tracker.screen is not None:
            await asyncio.to_thread(tracker.screen.stop)
        await asyncio.to_thread(camera.close)

    app = FastAPI(title="ShadowDesk", lifespan=lifespan)

    @app.middleware("http")
    async def only_our_pages(request: Request, call_next):
        # Reads from other sites are already blocked by the browser; anything
        # that changes state also needs an origin check.
        origin = request.headers.get("origin") if request.method not in ("GET", "HEAD") else None
        if not request_allowed(request.headers.get("host"), origin, allowed_hosts):
            return JSONResponse({"detail": "requests must come from ShadowDesk's own pages"}, status_code=403)
        response = await call_next(request)
        # Pages and the scripts they share change together, so the browser must check for a new
        # copy of each every time (cheap: an unchanged file answers 304). Without this it may keep
        # an old ui.js under a new page, and the page's script stops at the first missing helper.
        response.headers.setdefault("Cache-Control", "no-cache")
        return response
    app.state.hub = hub
    app.state.camera = camera
    app.state.tracker = tracker
    app.state.projector_size = projector_size

    async def set_pattern(pattern: str) -> None:
        if pattern not in PATTERNS and pattern not in LIGHT_PATTERNS:
            raise ValueError(f"unknown pattern {pattern!r}; expected one of {', '.join(PATTERNS)}")
        hub.pattern = pattern
        # Each view has its own reference photo of the desk.
        tracker.set_view((pattern, cur["name"]))
        await hub.broadcast({"type": "pattern", "pattern": pattern})

    # ---- pages ----

    def page_route(filename: str) -> Callable[[], FileResponse]:
        # No parameters, so nothing from the request can choose the file.
        def serve() -> FileResponse:
            return FileResponse(str(STATIC_DIR / filename))
        return serve

    for route, filename in (("/", "home.html"), ("/projector", "projector.html"), ("/setup", "setup.html"),
                            ("/calibrate", "calibrate.html"), ("/shadow", "shadow.html"),
                            ("/elements", "elements.html"), ("/airtouch", "airtouch.html")):
        app.add_api_route(route, page_route(filename), methods=["GET"])

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        roles = [c.role for c in hub.clients.values()]
        return {
            "status": "ok",
            "clients": len(roles),
            "projectors": roles.count("projector"),
            "camera_open": camera.is_open,
            "calibrated": state["calibration"] is not None,
            "shadow_running": tracker.running,
            "shadow_tracking": tracker.running and tracker.status()["has_reference"],
            "shadow_mode": tracker.mode,
            "scene": cur["name"],
            "elements": len(cur["scene"].zones),
            "airtouch_running": airtouch.running,
        }

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "projector": {"width": width, "height": height},
            "patterns": list(PATTERNS),
            "markers": markers.tolist(),
            "marker_names": list(MARKER_NAMES),
            "marker_radius": marker_radius(width, height),
        }

    # ---- camera ----

    @app.get("/api/cameras")
    def cameras() -> list[dict[str, Any]]:
        return camera.probe()

    @app.get("/api/cameras/names")
    def cameras_names() -> list[dict[str, Any]]:
        """Every camera Windows knows of, by number and name, without opening any of them (so it
        is quick and never disturbs a camera in use). Empty where names aren't available."""
        return [{"index": i, "name": name} for i, name in enumerate(camera_names())]

    @app.get("/api/camera")
    def camera_status() -> dict[str, Any]:
        return camera.status()

    @app.post("/api/camera/open")
    def camera_open(req: CameraOpen) -> dict[str, Any]:
        if (req.width is None) != (req.height is None):
            raise HTTPException(400, "give both width and height, or neither")
        tracker.stop()
        try:
            return camera.open(req.index, req.width, req.height)
        except CameraError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/camera/close")
    def camera_close() -> dict[str, Any]:
        tracker.stop()
        camera.close()
        return camera.status()

    @app.get("/api/camera/controls")
    def camera_controls() -> dict[str, Any]:
        try:
            return {"controls": camera.read_controls()}
        except CameraError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/camera/controls")
    def camera_set_controls(values: dict[str, float]) -> dict[str, Any]:
        try:
            return camera.set_controls(values)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except CameraError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/camera/lock")
    def camera_lock() -> dict[str, Any]:
        try:
            return camera.set_controls(LOCK_PRESET)
        except CameraError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/camera/driver-dialog")
    def camera_driver_dialog() -> dict[str, Any]:
        try:
            return {"opened": camera.open_driver_dialog()}
        except CameraError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/camera/snapshot.jpg")
    def camera_snapshot() -> Response:
        _, data = camera.jpeg()
        if data is None:
            raise HTTPException(503, "no camera frame yet")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/camera/stream")
    async def camera_stream(request: Request) -> StreamingResponse:
        return mjpeg_response(request, lambda: camera.latest()[0], camera.jpeg)

    # ---- calibration ----

    def require_frame():
        _, frame = camera.latest()
        if frame is None:
            raise HTTPException(409, "no camera frame: open a camera on the Setup page first")
        return frame

    def require_calibration():
        cal = state["calibration"]
        if cal is None:
            raise HTTPException(409, "not calibrated yet")
        return cal

    @app.get("/api/calibration")
    def calibration_status() -> dict[str, Any]:
        cal = state["calibration"]
        return {"calibrated": cal is not None, **(cal.to_json() if cal else {})}

    @app.post("/api/calibration/detect")
    def calibration_detect() -> dict[str, Any]:
        found = find_markers(require_frame())
        if found is None:
            raise HTTPException(
                422,
                "couldn't find the 5 markers. Show the 'corners' pattern, make sure all five are in the "
                "camera view, and dim the room; or drag the handles by hand.",
            )
        return {"camera_points": found.tolist()}

    @app.post("/api/calibration")
    def calibration_save(req: CalibrationPoints) -> dict[str, Any]:
        frame = require_frame()
        h, w = frame.shape[:2]
        try:
            cal = compute_calibration(req.camera_points, markers, (w, h), (width, height), camera.status()["index"])
        except CalibrationError as exc:
            raise HTTPException(400, str(exc)) from exc
        save_calibration(cal, calibration_path)
        state["calibration"] = cal
        tracker.forget_references("the calibration changed")
        return {"calibrated": True, **cal.to_json()}

    @app.post("/api/calibration/map")
    async def calibration_map(point: Point) -> dict[str, Any]:
        """Camera pixel -> projector pixel, and show a target there on the desk."""
        cal = require_calibration()
        x, y = (float(v) for v in cal.to_projector([[point.x, point.y]])[0])
        await hub.broadcast({"type": "target", "x": x, "y": y})
        return {"x": x, "y": y, "inside": 0 <= x <= width and 0 <= y <= height}

    @app.get("/api/calibration/warped/stream")
    async def calibration_warped(request: Request) -> StreamingResponse:
        """The camera image warped into projector space: the desk as the projector sees it."""

        def render() -> tuple[int, bytes | None]:
            frame_id, frame = camera.latest()
            cal = state["calibration"]
            if frame is None or cal is None:
                return frame_id, None
            try:
                warped = cal.warp(frame, 0.5)
            except CalibrationError:
                return frame_id, None
            ok, buf = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, 75])
            return frame_id, buf.tobytes() if ok else None

        return mjpeg_response(request, lambda: camera.latest()[0], render)

    # ---- shadow pointer ----

    @app.get("/api/shadow")
    def shadow_status() -> dict[str, Any]:
        return {**tracker.status(), "desk_control": desk.status()}

    @app.post("/api/shadow/start")
    def shadow_start() -> dict[str, Any]:
        try:
            tracker.start()
        except TrackingError as exc:
            raise HTTPException(409, str(exc)) from exc
        return tracker.status()

    @app.post("/api/shadow/stop")
    def shadow_stop() -> dict[str, Any]:
        tracker.stop()
        return tracker.status()

    @app.post("/api/shadow/reference")
    def shadow_reference() -> dict[str, Any]:
        if not tracker.running:
            raise HTTPException(409, "start the shadow pointer first")
        tracker.capture_reference()
        return tracker.status()

    @app.post("/api/shadow/settings")
    def shadow_settings(values: dict[str, float]) -> dict[str, Any]:
        try:
            tracker.update_settings(values)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return tracker.status()

    @app.get("/api/scene")
    def scene_get() -> dict[str, Any]:
        names = scene_names()
        catalogue = {**ACTION_TYPES, "scene": {**ACTION_TYPES["scene"], "options": {n: n for n in names}}}
        return {"name": cur["name"], "scenes": names, **cur["scene"].to_json(), "actions": catalogue,
                "widget_options": WIDGET_OPTIONS,
                "dry_run": dry_run, "fired": fired_log[::-1]}

    @app.put("/api/scene")
    async def scene_put(body: dict[str, Any]) -> dict[str, Any]:
        """Replace the active scene's elements."""
        try:
            new = parse_scene(body, projector_size)
        except ZoneError as exc:
            raise HTTPException(400, str(exc)) from exc
        save_scene(new, scene_path(scenes_dir, cur["name"]))
        await show_scene(cur["name"], new)
        # The projected picture changed, so this view's reference photo is stale.
        tracker.forget_references("the desk elements changed", current_only=True)
        return scene_get()

    @app.post("/api/scenes")
    async def scenes_create(req: SceneRequest) -> dict[str, Any]:
        """A new scene, empty or a copy of the current one; it becomes active."""
        try:
            name = check_scene_name(req.name)
        except ZoneError as exc:
            raise HTTPException(400, str(exc)) from exc
        if find_scene(name) is not None:
            raise HTTPException(409, f"there is already a scene called {find_scene(name)!r}")
        old_path = scene_path(scenes_dir, cur["name"])
        if not old_path.exists():
            save_scene(cur["scene"], old_path)  # keep the scene we're leaving in the list
        new = Scene(zones=list(cur["scene"].zones) if req.copy_current else [], hold=cur["scene"].hold,
                    press=cur["scene"].press, style=cur["scene"].style)
        save_scene(new, scene_path(scenes_dir, name))
        await show_scene(name, new)
        update_settings(settings_path, scene=name)
        return scene_get()

    @app.post("/api/scenes/activate")
    async def scenes_activate(req: SceneRequest) -> dict[str, Any]:
        try:
            await switch_scene(req.name)
        except ZoneError as exc:
            raise HTTPException(404, str(exc)) from exc
        return scene_get()

    @app.delete("/api/scenes/{name}")
    def scenes_delete(name: str) -> dict[str, Any]:
        found = find_scene(name)
        if found is None:
            raise HTTPException(404, f"there is no scene {name!r}")
        if found == cur["name"]:
            raise HTTPException(409, "switch to another scene before deleting this one")
        scene_path(scenes_dir, found).unlink(missing_ok=True)
        return scene_get()

    @app.post("/api/actions/check")
    def action_check(action: dict[str, Any]) -> dict[str, Any]:
        """Validate one action as the editor types it, and return its tidy form."""
        try:
            return {"action": validate_action(action)}
        except ZoneError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/scene/presets/media")
    def scene_preset_media() -> dict[str, Any]:
        return {"zones": [z.to_json() for z in media_controls(projector_size)]}

    @app.post("/api/scene/test/{zone_id}")
    async def scene_test(zone_id: str) -> dict[str, Any]:
        zone = next((z for z in cur["scene"].zones if z.id == zone_id), None)
        if zone is None:
            raise HTTPException(404, f"no element {zone_id!r}")
        await fire(zone, "test")
        return fired_log[-1]

    @app.post("/api/timer/reset")
    async def timer_reset_endpoint(body: dict[str, Any]) -> dict[str, Any]:
        zone_id = body.get("id")
        zone = next((z for z in cur["scene"].zones if z.id == zone_id), None)
        if zone is None or zone.widget != "timer":
            raise HTTPException(404, f"no timer or stopwatch element {zone_id!r}")
        res = timer_toggle(zone, reset=True)
        await hub.broadcast({"type": "timer", **res})
        return res

    @app.post("/api/timer/reset/{zone_id}")
    async def timer_reset_zone_endpoint(zone_id: str) -> dict[str, Any]:
        zone = next((z for z in cur["scene"].zones if z.id == zone_id), None)
        if zone is None or zone.widget != "timer":
            raise HTTPException(404, f"no timer or stopwatch element {zone_id!r}")
        res = timer_toggle(zone, reset=True)
        await hub.broadcast({"type": "timer", **res})
        return res

    @app.post("/api/desk-control")
    def desk_control(body: dict[str, Any]) -> dict[str, Any]:
        """Switch hands working the computer's mouse and windows on or off."""
        if not body.get("enabled"):
            desk.disable()
        else:
            if tracker.mode != "screen" or not state.get("display"):
                raise HTTPException(409, "switch to Windows apps mode and pick the projector's display first")
            try:
                desk.enable(state["display"], projector_size)
            except ActionError as exc:
                raise HTTPException(409, str(exc)) from exc
        return desk.status()

    @app.get("/api/calendar")
    def calendar_status() -> dict[str, Any]:
        return calendar.status()

    @app.put("/api/calendar")
    async def calendar_connect(body: dict[str, Any]) -> dict[str, Any]:
        """Connect (or, with url null, disconnect) the calendar by its secret iCal address."""
        url = body.get("url")
        if url is not None:
            try:
                url = check_url(url)
            except CalendarError as exc:
                raise HTTPException(400, str(exc)) from exc
        update_settings(settings_path, calendar_url=url)
        await asyncio.to_thread(calendar.refresh_now)  # read it now, so the answer says if it works
        return calendar.status()

    @app.put("/api/calendar/color")
    async def calendar_color(body: dict[str, Any]) -> dict[str, Any]:
        """The ticker colour for events that don't bring their own (null for the default)."""
        color = body.get("color")
        if color is not None and check_color(color) is None:
            raise HTTPException(400, "pick a colour like #039be5")
        update_settings(settings_path, calendar_color=check_color(color) if color else None)
        status = calendar.status()
        await hub.broadcast({"type": "calendar", **status})
        return status

    # ---- Google sign-in ----

    @app.put("/api/google/client")
    def google_client(body: dict[str, Any]) -> dict[str, Any]:
        """Save the OAuth client (ID and secret, or the downloaded JSON)."""
        try:
            google.save_client(body)
        except GoogleError as exc:
            raise HTTPException(400, str(exc)) from exc
        return calendar.status()

    @app.post("/api/google/start")
    def google_start(request: Request) -> dict[str, Any]:
        """The Google page to open; Google sends the browser back to /api/google/callback here."""
        # Google's desktop clients take any loopback port; it prefers 127.0.0.1 over "localhost".
        host = request.headers["host"].replace("localhost", "127.0.0.1", 1)
        try:
            return {"url": google.start(f"http://{host}/api/google/callback")}
        except GoogleError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/google/callback", response_class=HTMLResponse)
    async def google_callback(state: str = "", code: str = "", error: str = "") -> HTMLResponse:
        if error:
            ok, text = False, f"Google sign-in didn't finish ({error})."
        else:
            try:
                await asyncio.to_thread(google.finish, state, code)
                await asyncio.to_thread(calendar.refresh_now)
                ok, text = True, "Signed in to Google Calendar. You can close this tab."
            except GoogleError as exc:
                ok, text = False, str(exc)
        colour = "#1f7a3a" if ok else "#c0352b"
        page = ("<!doctype html><meta charset=utf-8><title>ShadowDesk</title>"
                "<body style='font:16px system-ui;display:grid;place-items:center;height:90vh;margin:0'>"
                f"<p style='color:{colour}'></p><script>document.querySelector('p').textContent = "
                # The text can include the "error" value from the address bar: escape < and > so
                # nothing in it can close this script and run its own.
                f"{json.dumps(text).replace('<', r'\u003c').replace('>', r'\u003e')};</script></body>")
        return HTMLResponse(page, status_code=200 if ok else 400)

    @app.post("/api/google/sign-out")
    async def google_sign_out() -> dict[str, Any]:
        await asyncio.to_thread(google.sign_out)
        await asyncio.to_thread(calendar.refresh_now)
        return calendar.status()

    @app.get("/api/airtouch")
    def airtouch_status() -> dict[str, Any]:
        return airtouch_view()

    @app.put("/api/airtouch")
    async def airtouch_set(body: dict[str, Any]) -> dict[str, Any]:
        """Turn airtouch on or off, pick the webcam, and bind swipes to actions (null for none)."""
        enabled, camera_index, bindings = body.get("enabled"), body.get("camera"), body.get("bindings")
        if not isinstance(enabled, bool):
            raise HTTPException(400, "enabled must be true or false")
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or not 0 <= camera_index <= 9:
            raise HTTPException(400, "camera must be a number from 0 to 9")
        if enabled and camera.status()["index"] == camera_index:
            # a camera opens in one place at a time: taking it would stop the desk camera
            raise HTTPException(409, f"camera {camera_index} is the desk camera; pick the computer's webcam")
        if not isinstance(bindings, dict) or set(bindings) - set(GESTURES):
            raise HTTPException(400, f"bindings must be an object with only these gestures: {', '.join(GESTURES)}")
        try:
            clean = {g: validate_action(a) for g, a in bindings.items() if a is not None}
        except ZoneError as exc:
            raise HTTPException(400, str(exc)) from exc
        update_settings(settings_path, airtouch={"enabled": enabled, "camera": camera_index, "bindings": clean})
        await asyncio.to_thread(apply_airtouch)
        return airtouch_view()

    @app.get("/api/airtouch/stream")
    async def airtouch_stream(request: Request) -> StreamingResponse:
        """The webcam airtouch is watching, mirrored, with the moving hand's path drawn on.
        Waits for pictures while airtouch is off."""
        return mjpeg_response(request, airtouch.frame_id, airtouch.jpeg)

    @app.get("/api/weather")
    def weather_status() -> dict[str, Any]:
        return weather.status()

    @app.put("/api/weather")
    async def weather_place(body: dict[str, Any]) -> dict[str, Any]:
        """Set the weather's place by name ("Berkeley", "Paris, France"), or clear it with null."""
        query = body.get("place")
        place = None
        if query is not None:
            try:
                place = await asyncio.to_thread(geocode, query, weather_fetch)
            except WeatherError as exc:
                raise HTTPException(400, str(exc)) from exc
        update_settings(settings_path, weather_place=place)
        await asyncio.to_thread(weather.refresh_now)  # read it now, so the answer says if it works
        return weather.status()

    @app.get("/api/now-playing")
    def now_playing_status() -> dict[str, Any]:
        return now_playing.status()

    @app.get("/api/now-playing/art")
    def now_playing_art() -> Response:
        """The current cover, already faded so it can't read as shadow (any ?v= is for caching)."""
        if now_playing.art is None:
            raise HTTPException(404, "no cover art")
        return Response(now_playing.art, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/assistant")
    async def assistant_ask(body: dict[str, Any]) -> dict[str, Any]:
        """What the owner said to Son in, Son's reply out. Every page sees Son think and answer."""
        text = body.get("text")
        await hub.broadcast({"type": "assistant", "state": "thinking", "heard": text if isinstance(text, str) else ""})
        try:
            answer = await assistant.ask(text)
        except ToolError as exc:  # nothing usable was heard
            await hub.broadcast({"type": "assistant", "state": "idle"})
            raise HTTPException(400, str(exc)) from exc
        except AssistantError as exc:
            log.warning("assistant: %s", exc)
            await hub.broadcast({"type": "assistant", "state": "error", "error": str(exc)})
            raise HTTPException(503, str(exc)) from exc
        await hub.broadcast({"type": "assistant", "state": "speaking", **answer})
        return answer

    # Son's LiveKit voice agent thinks elsewhere but acts through the same whitelisted tools.
    @app.get("/api/assistant/tools")
    def assistant_tools() -> list[dict[str, Any]]:
        return assistant.tool_schemas()

    @app.post("/api/assistant/tools/{name}")
    async def assistant_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        result, ok = await assistant.run_tool(name, args)
        return {"ok": ok, "result": result}

    SON_STATES = ("idle", "listening", "thinking", "speaking", "error")

    @app.post("/api/assistant/state")
    async def assistant_state(body: dict[str, Any]) -> dict[str, Any]:
        """The voice agent's state, so the wall's Son tile shows it too."""
        state = body.get("state")
        if state not in SON_STATES:
            raise HTTPException(400, f"state must be one of {', '.join(SON_STATES)}")
        await hub.broadcast({"type": "assistant", "state": state, "heard": "", "reply": "",
                             "error": str(body.get("error") or "")[:200], "voice": True})
        return {"ok": True}

    @app.post("/api/assistant/forget")
    def assistant_forget() -> dict[str, Any]:
        assistant.forget()
        return {"ok": True}

    @app.get("/api/screens")
    def screens() -> dict[str, Any]:
        found = screen_lister()
        return {"screens": found, "suggested": pick_projector_screen(found, width, height),
                "projector": {"width": width, "height": height}}

    @app.post("/api/shadow/mode")
    def shadow_mode(req: ModeRequest) -> dict[str, Any]:
        try:
            if req.mode == "screen":
                found = screen_lister()
                index = req.screen if req.screen is not None else pick_projector_screen(found, width, height)
                if index is None:
                    raise HTTPException(409, "pick which display is the projector")
                chosen = next((s for s in found if s["index"] == index), None)
                if chosen is None:
                    raise HTTPException(409, f"there is no display {index}")
                if (chosen["width"], chosen["height"]) != (width, height):
                    raise HTTPException(
                        409,
                        f"display {index} is {chosen['width']}x{chosen['height']}, but the projector is set to "
                        f"{width}x{height}: pick the projector's display, or restart with matching --width/--height",
                    )
                label = f"display {index}" + (f" ({chosen['model']})" if chosen.get("model") else "")
                capture = ScreenCapture(grabber_factory(index), detection_size, description=label)
                tracker.set_mode("screen", capture)
                state["display"] = {**chosen, "label": label}
            else:
                tracker.set_mode(req.mode)
                desk.disable()  # nothing to control: the ShadowDesk page covers the projector
        except (ValueError, TrackingError) as exc:
            raise HTTPException(409 if isinstance(exc, TrackingError) else 400, str(exc)) from exc
        return tracker.status()

    @app.post("/api/shadow/light")
    def shadow_light() -> dict[str, Any]:
        loop = state["loop"]
        before = hub.pattern

        def show(name: str) -> None:
            asyncio.run_coroutine_threadsafe(set_pattern(f"light-{name}"), loop).result(timeout=3)

        def restore() -> None:
            asyncio.run_coroutine_threadsafe(set_pattern(before), loop).result(timeout=3)

        try:
            tracker.measure_light(show, restore)
        except TrackingError as exc:
            raise HTTPException(409, str(exc)) from exc
        return tracker.status()

    @app.get("/api/shadow/debug/stream")
    async def shadow_debug(request: Request) -> StreamingResponse:
        return mjpeg_response(request, tracker.debug_id, tracker.debug_jpeg)

    # ---- websocket hub ----

    async def handle(ws: WebSocket, client: Client, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "sim_pointer":
            await on_pointer(parse_sim_pointer(msg, width, height))
        elif kind == "set_pattern":
            await set_pattern(msg.get("pattern"))
        elif kind == "display_info":
            if client.role != "projector":
                raise ValueError("only projector pages report display_info")
            client.display = parse_display_info(msg)
            await hub.broadcast(hub.displays_message())
        elif kind == "timer_reset":
            zone_id = msg.get("id")
            zone = next((z for z in cur["scene"].zones if z.id == zone_id), None)
            if zone is not None and zone.widget == "timer":
                await hub.broadcast({"type": "timer", **timer_toggle(zone, reset=True)})
        else:
            raise ValueError(f"unknown message type {kind!r}")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        role = ws.query_params.get("role", "projector")
        if not request_allowed(ws.headers.get("host"), ws.headers.get("origin"), allowed_hosts):
            await ws.close(code=1008)  # another website trying to drive the pointer
            return
        await ws.accept()
        if role not in ROLES:
            await ws.send_json({"type": "error", "error": f"unknown role {role!r}"})
            await ws.close(code=1008)
            return
        client = Client(id=next(ids), role=role)
        hub.clients[ws] = client
        await ws.send_json({
            "type": "hello",
            "id": client.id,
            "projector": {"width": width, "height": height},
            "pattern": hub.pattern,
            "markers": markers.tolist(),
            "marker_radius": marker_radius(width, height),
            "light_colours": LIGHT_COLOURS,
        })
        await ws.send_json(scene_message())
        await ws.send_json({"type": "calendar", **calendar.status()})
        await ws.send_json({"type": "now_playing", "playing": now_playing.current})
        await ws.send_json({"type": "weather", **weather.status()})
        if hub.last_pointer is not None:
            await ws.send_json(hub.last_pointer.to_message())
        if role == "projector":
            await hub.broadcast(hub.displays_message())  # includes this page
        else:
            await ws.send_json(hub.displays_message())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        raise ValueError("message must be a JSON object")
                    await handle(ws, client, msg)
                except ValueError as exc:  # json.JSONDecodeError is a ValueError
                    log.warning("rejected message %r: %s", raw[:200], exc)
                    await ws.send_json({"type": "error", "error": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.pop(ws, None)
            if client.role == "projector":
                await hub.broadcast(hub.displays_message())

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app
