"""Elements on the desk: projected buttons that fire an action when touched.

An element is a rectangle in projector pixels with a label and one action.
The layout is saved as a scene file (data/scenes/<name>.json). Anything
invalid, including an unknown action type, is rejected with a clear message
instead of being skipped.
"""

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import urlparse

from shadowdesk.keys import ShortcutError, format_shortcut, parse_shortcut


class ZoneError(ValueError):
    """An element or scene file is invalid."""


# Action types and their options. Add a type here and in actions.py to offer it.
MEDIA_KEYS: dict[str, str] = {
    "play_pause": "Play / pause",
    "next": "Next track",
    "previous": "Previous track",
    "volume_up": "Volume up",
    "volume_down": "Volume down",
    "mute": "Mute",
}
# Each type has one value field: either picked from `options`, or typed in
# (`placeholder` shows an example).
ACTION_TYPES: dict[str, dict[str, Any]] = {
    "media": {"label": "Media key", "field": "key", "options": MEDIA_KEYS},
    "keys": {"label": "Keyboard shortcut", "field": "keys", "placeholder": "ctrl+shift+m",
             "default_label": "Shortcut"},
    "open_url": {"label": "Open website", "field": "url", "placeholder": "https://example.com",
                 "default_label": "Website"},
    "scene": {"label": "Switch scene", "field": "scene", "placeholder": "music",
              "default_label": "Scene"},
    "open": {"label": "Open app or file", "field": "path",
             "placeholder": r"C:\Program Files\App\app.exe", "default_label": "Open"},
    # Things in the room: a smart plug, a lamp, a Home Assistant webhook... anything with a web address.
    "http_get": {"label": "Call an address (GET)", "field": "url", "default_label": "Device",
                 "placeholder": "http://192.168.1.50/relay/0?turn=toggle"},
    "http_post": {"label": "Call an address (POST)", "field": "url", "default_label": "Device",
                  "placeholder": "http://homeassistant.local:8123/api/webhook/lamp"},
    # An Arduino on USB switching real lamps through relays (see arduino/shadowdesk_lamps).
    "arduino": {"label": "Arduino (lamp or relay)", "field": "command", "placeholder": "lamp1 toggle",
                "default_label": "Lamp"},
}
HTTP_ACTIONS = ("http_get", "http_post")
ARDUINO_COMMAND_RE = re.compile(r"^[a-z][a-z0-9_]{0,19} (on|off|toggle)$")
# Icons an element can show on the desk (drawn by static/icons.js). With no
# icon chosen, the page picks one from the action.
ELEMENT_ICONS = (
    "play_pause", "next", "previous", "volume_up", "volume_down", "mute",
    "keyboard", "globe", "launch", "layers", "star", "home", "music", "bulb", "power", "zap",
    "stopwatch",
)

# Widgets: elements that show live content. The clock, calendar and weather only
# show; now playing also presses its action (play / pause by default) when pinched.
# The ball is a glass ball that rolls freely over the whole desk, pushed by shadows.
WIDGETS = {"clock": "Clock", "calendar": "Calendar", "now_playing": "Now playing",
           "weather": "Weather", "bars": "Volume bars", "ball": "Glass ball", "assistant": "Son",
           "timer": "Stopwatch", "volume": "Volume slider", "flip_clock": "Flip clock"}
# Widgets that roam the desk instead of sitting in a tile: their rectangle is only
# where they start and how big they are, so it is never pressed or dragged.
FREE_WIDGETS = ("ball",)

# Each widget's settings (its "edit widget" panel). A setting is either on/off
# ("default" is a bool) or one of a few "choices" (the first is the default).
# Scenes store every setting, filled in with the defaults, so the pages can rely on them.
WIDGET_OPTIONS: dict[str, dict[str, dict[str, Any]]] = {
    "clock": {
        "seconds": {"label": "Show seconds", "default": True},
        "date": {"label": "Show the date", "default": True},
        "hour24": {"label": "24-hour time", "default": False},
    },
    # Three flip cards stacked (hours, minutes, seconds), straight on the desk with no tile
    "flip_clock": {
        "hour24": {"label": "24-hour time", "default": False},
    },
    "calendar": {
        "locations": {"label": "Show where", "default": True},
    },
    "now_playing": {
        "art": {"label": "Show the cover", "default": True},
        "progress": {"label": "Show the progress bar", "default": True},
        "volume": {"label": "Show the volume", "default": True},
    },
    "weather": {
        "units": {"label": "Units", "choices": {"f": "°F", "c": "°C"}},
        "forecast": {"label": "Show the forecast", "default": True},
    },
    # A stopwatch: counts up, rings every designated interval
    "timer": {
        "minutes": {"label": "Ring every", "choices": {"25": "25 minutes", "1": "1 minute", "2": "2 minutes",
                                                       "5": "5 minutes", "10": "10 minutes", "15": "15 minutes",
                                                       "20": "20 minutes", "30": "30 minutes", "45": "45 minutes",
                                                       "60": "60 minutes"}},
    },
    "volume": {},  # drag a fingertip along the track to set the system volume
    "bars": {},  # dances while something plays, as tall as the system volume; nothing to set
    # Son, the voice assistant: pressing the tile starts listening
    "assistant": {
        "transcript": {"label": "Show what Son heard", "default": True},
    },
    "ball": {
        "tint": {"label": "Glass", "choices": {"black": "Black", "clear": "Clear", "blue": "Blue", "green": "Green",
                                               "rose": "Rose", "amber": "Amber"}},
    },
}

# Keys that keep firing while the finger stays on them, and how often (seconds).
REPEATING = {"volume_up": 0.35, "volume_down": 0.35}

MIN_SIZE = 40  # projector pixels: smaller than a fingertip shadow is untouchable
# The move grip: a square in each element's top-left corner, pinched to drag
# the element. Kept in step with GRIP_* in static/projector.html and elements.html.
GRIP_FRACTION, GRIP_MIN, GRIP_MAX = 0.32, 36.0, 72.0
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
SCENE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")
DEFAULT_SCENE = "default"
PRESS_MODES = ("pinch", "touch")
# How a scene's elements look on the desk: "wii" is the light glass tiles, "drawn" is
# thin hand-drawn ink outlines and handwriting on bare white.
UI_STYLES = ("wii", "drawn")


def check_scene_name(name: Any) -> str:
    """Scene names become file names, so: letters, digits, spaces, '-' and '_'."""
    if not isinstance(name, str) or not SCENE_RE.match(name.strip()):
        raise ZoneError(f"scene name {name!r} must be 1-40 letters, digits, spaces, '-' or '_'")
    return name.strip()


def scene_path(scenes_dir: Path, name: str) -> Path:
    return scenes_dir / f"{check_scene_name(name)}.json"


def list_scenes(scenes_dir: Path) -> list[str]:
    if not scenes_dir.is_dir():
        return []
    return sorted((p.stem for p in scenes_dir.glob("*.json") if SCENE_RE.match(p.stem)), key=str.lower)


def _in_polygon(px: float, py: float, pts: list[tuple[float, float]]) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        if (y1 > py) != (y2 > py) and px < x1 + (py - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _edge_distance(px: float, py: float, pts: list[tuple[float, float]]) -> float:
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        dx, dy = x2 - x1, y2 - y1
        t = 0.0 if dx == dy == 0 else min(max(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy), 0.0), 1.0)
        best = min(best, ((px - x1 - t * dx) ** 2 + (py - y1 - t * dy) ** 2) ** 0.5)
    return best


@dataclass
class Zone:
    id: str
    label: str
    x: float
    y: float
    w: float
    h: float
    action: dict[str, Any] | None  # None only for widgets that just show something
    repeat: float | None = None  # seconds between repeats while held; None fires once per touch
    icon: str | None = None      # one of ELEMENT_ICONS; None = the action's usual icon
    widget: str | None = None    # one of WIDGETS, or None for a plain button
    options: dict[str, Any] | None = None  # the widget's settings (WIDGET_OPTIONS), None for buttons
    # A drawn zone: an outline inside the rectangle, as points from 0 to 1 across and down it, so
    # moving or resizing the rectangle moves the outline with it. None for an ordinary rectangle.
    shape: list[list[float]] | None = None

    def outline(self) -> list[tuple[float, float]]:
        """The drawn outline in projector pixels (the rectangle's corners if it has none)."""
        if self.shape is None:
            return [(self.x, self.y), (self.x + self.w, self.y), (self.x + self.w, self.y + self.h),
                    (self.x, self.y + self.h)]
        return [(self.x + u * self.w, self.y + v * self.h) for u, v in self.shape]

    def contains(self, px: float, py: float, margin: float = 0.0) -> bool:
        if not (self.x - margin <= px <= self.x + self.w + margin
                and self.y - margin <= py <= self.y + self.h + margin):
            return False
        if self.shape is None:
            return True
        pts = self.outline()
        return _in_polygon(px, py, pts) or (margin > 0 and _edge_distance(px, py, pts) <= margin)

    def grip_size(self) -> float:
        """Side of the square move grip in the top-left corner (the pages draw the same)."""
        return min(max(min(self.w, self.h) * GRIP_FRACTION, GRIP_MIN), GRIP_MAX)

    def in_grip(self, px: float, py: float) -> bool:
        if self.shape is not None:  # a drawn zone has no tile to pick up: move it in the editor
            return False
        g = self.grip_size()
        return self.x <= px <= self.x + g and self.y <= py <= self.y + g

    def slider_level(self, px: float) -> float:
        """0 to 1 for a fingertip at px along a slider's track (which stops short of the corner grip)."""
        g = self.grip_size()
        return min(max((px - (self.x + g)) / max(self.w - 2 * g, 1.0), 0.0), 1.0)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def validate_action(action: Any) -> dict[str, Any]:
    if not isinstance(action, dict):
        raise ZoneError("action must be an object like {\"type\": \"media\", \"key\": \"play_pause\"}")
    kind = action.get("type")
    spec = ACTION_TYPES.get(kind)
    if spec is None:
        raise ZoneError(f"unknown action type {kind!r}; known types: {', '.join(ACTION_TYPES)}")
    field = spec["field"]
    value = action.get(field)
    if "options" in spec:
        if value not in spec["options"]:
            raise ZoneError(f"unknown {kind} {field} {value!r}; known: {', '.join(spec['options'])}")
    elif kind == "keys":
        try:
            value = format_shortcut(parse_shortcut(value))
        except ShortcutError as exc:
            raise ZoneError(str(exc)) from exc
    elif kind in ("open_url", *HTTP_ACTIONS):
        url = urlparse(value) if isinstance(value, str) else None
        if url is None or url.scheme not in ("http", "https") or not url.netloc or len(value) > 2000:
            raise ZoneError("an address must be a full http:// or https:// address")
    elif kind == "arduino":
        value = value.strip().lower() if isinstance(value, str) else value
        if not isinstance(value, str) or not ARDUINO_COMMAND_RE.match(value):
            raise ZoneError("an Arduino command is a name and on, off or toggle, like 'lamp1 toggle'")
    elif kind == "scene":
        try:
            value = check_scene_name(value)
        except ZoneError as exc:
            raise ZoneError(f"switch scene: {exc}") from exc
    elif kind == "open":
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise ZoneError("give the full path of the app or file to open")
        value = value.strip().strip('"')
        if not PureWindowsPath(value).is_absolute():
            raise ZoneError(rf"{value!r} must be a full path, like C:\Program Files\App\app.exe")
    return {"type": kind, field: value}


def widget_options(widget: str, given: Any, where: str) -> dict[str, Any]:
    """The widget's settings with the defaults filled in; ZoneError for anything unknown."""
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ZoneError(f"{where}: options must be an object")
    spec = WIDGET_OPTIONS[widget]
    unknown = sorted(set(given) - set(spec))
    if unknown:
        known = ", ".join(spec) or "none"
        raise ZoneError(f"{where}: unknown {widget} option {unknown[0]!r}; known: {known}")
    out: dict[str, Any] = {}
    for key, opt in spec.items():
        if "choices" in opt:
            value = given.get(key, next(iter(opt["choices"])))
            if value not in opt["choices"]:
                raise ZoneError(f"{where}: {key} must be one of {', '.join(opt['choices'])}, got {value!r}")
        else:
            value = given.get(key, opt["default"])
            if not isinstance(value, bool):
                raise ZoneError(f"{where}: {key} must be true or false")
        out[key] = value
    return out


def _num(data: dict[str, Any], key: str, where: str) -> float:
    v = data.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise ZoneError(f"{where}: '{key}' must be a number")
    return float(v)


def parse_shape(data: Any, where: str) -> list[list[float]] | None:
    """A drawn outline: 3 to 64 points, each [across, down] from 0 to 1 inside the zone's rectangle."""
    if data is None:
        return None
    ok = isinstance(data, list) and 3 <= len(data) <= 64
    pts: list[list[float]] = []
    for p in data if ok else []:
        if (not isinstance(p, list) or len(p) != 2 or any(isinstance(c, bool) or not isinstance(c, (int, float))
                                                          or not 0 <= c <= 1 for c in p)):
            ok = False
            break
        pts.append([float(p[0]), float(p[1])])
    if not ok:
        raise ZoneError(f"{where}: shape must be 3 to 64 points like [0.2, 0.5], each from 0 to 1")
    return pts


def parse_zone(data: Any, projector_size: tuple[int, int]) -> Zone:
    if not isinstance(data, dict):
        raise ZoneError("each element must be an object")
    zid = data.get("id")
    if not isinstance(zid, str) or not ID_RE.match(zid):
        raise ZoneError(f"element id {zid!r} must be 1-40 letters, digits, '-' or '_'")
    where = f"element {zid!r}"
    label = data.get("label", "")
    if not isinstance(label, str) or len(label) > 40:
        raise ZoneError(f"{where}: label must be text of at most 40 characters")
    try:
        label.encode("utf-8")
    except UnicodeEncodeError as exc:  # a lone surrogate from a mangled paste or encoding
        raise ZoneError(f"{where}: label has a broken character; retype it") from exc
    x, y, w, h = (_num(data, k, where) for k in ("x", "y", "w", "h"))
    if w < MIN_SIZE or h < MIN_SIZE:
        raise ZoneError(f"{where}: at least {MIN_SIZE}x{MIN_SIZE} px, so a fingertip can land on it")
    pw, ph = projector_size
    if x < 0 or y < 0 or x + w > pw or y + h > ph:
        raise ZoneError(f"{where}: must sit inside the {pw}x{ph} projector area")
    repeat = data.get("repeat")
    if repeat is not None:
        if isinstance(repeat, bool) or not isinstance(repeat, (int, float)) or not 0.1 <= repeat <= 5:
            raise ZoneError(f"{where}: repeat must be between 0.1 and 5 seconds, or null")
        repeat = float(repeat)
    icon = data.get("icon")
    if icon is not None and icon not in ELEMENT_ICONS:
        raise ZoneError(f"{where}: unknown icon {icon!r}; known: {', '.join(ELEMENT_ICONS)}")
    widget = data.get("widget")
    if widget is not None and widget not in WIDGETS:
        raise ZoneError(f"{where}: unknown widget {widget!r}; known: {', '.join(WIDGETS)}")
    options = None
    if widget is not None:
        options = widget_options(widget, data.get("options"), where)
    elif data.get("options"):
        raise ZoneError(f"{where}: only widgets have options")
    shape = parse_shape(data.get("shape"), where) if widget is None else None
    action = None
    if widget is None or data.get("action") is not None:  # widgets may have no action
        try:
            action = validate_action(data.get("action"))
        except ZoneError as exc:
            raise ZoneError(f"{where}: {exc}") from exc
    return Zone(id=zid, label=label, x=x, y=y, w=w, h=h, action=action, repeat=repeat, icon=icon, widget=widget,
                options=options, shape=shape)


@dataclass
class Scene:
    zones: list[Zone]
    hold: float = 0.25    # seconds the fingertip must stay on an element before it fires
    press: str = "pinch"  # how elements are pressed: "pinch" (a click) or "touch" (rest on it)
    style: str = "wii"    # how the elements look: one of UI_STYLES

    def pressable(self) -> list[Zone]:
        """The elements a pointer can press or drag (not free-roaming widgets)."""
        return [z for z in self.zones if z.widget not in FREE_WIDGETS]

    def to_json(self) -> dict[str, Any]:
        return {"hold": self.hold, "press": self.press, "style": self.style,
                "zones": [z.to_json() for z in self.zones]}


def parse_scene(data: Any, projector_size: tuple[int, int]) -> Scene:
    if not isinstance(data, dict) or not isinstance(data.get("zones"), list):
        raise ZoneError("a scene must be an object with a 'zones' list")
    hold = data.get("hold", 0.25)
    if isinstance(hold, bool) or not isinstance(hold, (int, float)) or not 0.05 <= hold <= 3:
        raise ZoneError("hold must be between 0.05 and 3 seconds")
    press = data.get("press", "pinch")
    if press not in PRESS_MODES:
        raise ZoneError(f"press must be one of {', '.join(PRESS_MODES)}, got {press!r}")
    style = data.get("style", "wii")  # scenes saved before styles existed are Wii
    if style not in UI_STYLES:
        raise ZoneError(f"style must be one of {', '.join(UI_STYLES)}, got {style!r}")
    zones = [parse_zone(z, projector_size) for z in data["zones"]]
    ids = [z.id for z in zones]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ZoneError(f"element ids must be unique; repeated: {', '.join(dupes)}")
    return Scene(zones=zones, hold=float(hold), press=press, style=style)


def load_scene(path: Path, projector_size: tuple[int, int]) -> Scene:
    """The saved scene, an empty one if there is no file, or ZoneError if it's broken."""
    if not path.exists():
        return Scene(zones=[])
    try:
        return parse_scene(json.loads(path.read_text(encoding="utf-8")), projector_size)
    except (json.JSONDecodeError, ZoneError) as exc:
        raise ZoneError(f"{path} is not a valid scene ({exc}); fix or delete it") from exc


def save_scene(scene: Scene, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(scene.to_json(), indent=2), encoding="utf-8")
    os.replace(tmp, path)


def media_controls(projector_size: tuple[int, int]) -> list[Zone]:
    """A row of media buttons along the bottom of the desk."""
    pw, ph = projector_size
    keys = [("previous", "Previous"), ("play_pause", "Play / pause"), ("next", "Next"),
            ("volume_down", "Volume down"), ("volume_up", "Volume up"), ("mute", "Mute")]
    w = h = round(min(pw, ph) * 0.13)  # square tiles: they show an icon
    gap = round(pw * 0.015)
    total = len(keys) * w + (len(keys) - 1) * gap
    x0, y = (pw - total) / 2, ph - h - round(ph * 0.06)
    return [
        Zone(id=key.replace("_", "-"), label=label, x=x0 + i * (w + gap), y=y, w=w, h=h,
             action={"type": "media", "key": key}, repeat=REPEATING.get(key), icon=key)
        for i, (key, label) in enumerate(keys)
    ]
