import pytest

from shadowdesk import actions
from shadowdesk.actions import MEDIA_VK, perform
from shadowdesk.keys import ShortcutError, parse_shortcut
from shadowdesk.zones import (
    MEDIA_KEYS,
    Scene,
    ZoneError,
    load_scene,
    media_controls,
    parse_scene,
    parse_zone,
    save_scene,
    validate_action,
)

SIZE = (1920, 1080)


def element(**over):
    z = {"id": "play", "label": "Play", "x": 100, "y": 100, "w": 200, "h": 150,
         "action": {"type": "media", "key": "play_pause"}}
    z.update(over)
    return z


def test_valid_element():
    z = parse_zone(element(repeat=0.5), SIZE)
    assert (z.id, z.w, z.repeat, z.action) == ("play", 200.0, 0.5, {"type": "media", "key": "play_pause"})
    assert z.contains(150, 150) and not z.contains(50, 150)


@pytest.mark.parametrize("bad, message", [
    ({"action": {"type": "launch_rockets"}}, "unknown action type 'launch_rockets'"),
    ({"action": {"type": "media", "key": "eject"}}, "unknown media key 'eject'"),
    ({"action": "play"}, "action must be an object"),
    ({"x": 1800}, "inside the 1920x1080"),
    ({"w": 20}, "at least 40x40"),
    ({"id": "has spaces"}, "letters, digits"),
    ({"repeat": 0}, "repeat must be between"),
    ({"x": "left"}, "'x' must be a number"),
])
def test_bad_elements_are_refused(bad, message):
    with pytest.raises(ZoneError, match=message):
        parse_zone(element(**bad), SIZE)


def test_duplicate_ids_are_refused():
    with pytest.raises(ZoneError, match="repeated: play"):
        parse_scene({"zones": [element(), element(x=500)]}, SIZE)


def test_hold_time_is_checked():
    with pytest.raises(ZoneError, match="hold"):
        parse_scene({"hold": 10, "zones": []}, SIZE)


def test_save_and_load(tmp_path):
    path = tmp_path / "scenes" / "default.json"
    save_scene(parse_scene({"hold": 0.4, "zones": [element()]}, SIZE), path)
    scene = load_scene(path, SIZE)
    assert scene.hold == 0.4 and scene.zones[0].label == "Play"


def test_no_file_is_an_empty_desk(tmp_path):
    assert load_scene(tmp_path / "default.json", SIZE).zones == []


def test_broken_file_fails_loudly(tmp_path):
    path = tmp_path / "default.json"
    path.write_text('{"zones": [{"id": "x", "action": {"type": "nope"}}]}')
    with pytest.raises(ZoneError, match="not a valid scene"):
        load_scene(path, SIZE)


def test_media_preset_is_valid_and_fits():
    zones = media_controls(SIZE)
    parse_scene(Scene(zones=zones).to_json(), SIZE)  # raises if anything is off
    assert {z.action["key"] for z in zones} == set(MEDIA_KEYS)
    assert all(z.repeat for z in zones if "volume" in z.action["key"])
    assert all(z.repeat is None for z in zones if "volume" not in z.action["key"])


# ---- actions ----

def test_every_media_key_has_a_windows_key_code():
    assert set(MEDIA_VK) == set(MEDIA_KEYS)


def test_dry_run_only_logs(monkeypatch):
    pressed = []
    monkeypatch.setattr(actions, "_press_key", pressed.append)
    assert perform({"type": "media", "key": "volume_up"}, dry_run=True) == "dry run: media key volume_up"
    assert pressed == []


def test_real_run_presses_the_key(monkeypatch):
    pressed = []
    monkeypatch.setattr(actions, "_press_key", pressed.append)
    perform({"type": "media", "key": "next"}, dry_run=False)
    assert pressed == [0xB0]


def test_unknown_action_is_refused_not_skipped():
    with pytest.raises(ZoneError, match="unknown action type"):
        perform({"type": "format_disk"}, dry_run=True)


# ---- shortcuts, websites, apps ----


@pytest.mark.parametrize("text, names", [
    ("ctrl+shift+m", ["ctrl", "shift", "m"]),
    ("Control + Alt + Delete", ["ctrl", "alt", "delete"]),
    ("win+left", ["win", "left"]),
    ("F5", ["f5"]),
    ("ctrl+.", ["ctrl", "period"]),
])
def test_shortcuts_parse(text, names):
    assert parse_shortcut(text) == names


@pytest.mark.parametrize("text, message", [
    ("", "must be text"),
    ("ctrl+", "empty part"),
    ("m+ctrl", "isn't a modifier"),
    ("ctrl+shift", "needs a key"),
    ("ctrl+ctrl+a", "repeats a modifier"),
    ("ctrl+banana", "unknown key 'banana'"),
])
def test_bad_shortcuts_are_explained(text, message):
    with pytest.raises(ShortcutError, match=message):
        parse_shortcut(text)


def test_shortcut_is_stored_tidy():
    assert validate_action({"type": "keys", "keys": " Ctrl + Shift + M "}) == {"type": "keys", "keys": "ctrl+shift+m"}


@pytest.mark.parametrize("action, message", [
    ({"type": "open_url", "url": "javascript:alert(1)"}, "http:// or https://"),
    ({"type": "open_url", "url": "example.com"}, "http:// or https://"),
    ({"type": "open", "path": "notepad.exe"}, "must be a full path"),
    ({"type": "open", "path": ""}, "full path"),
])
def test_bad_websites_and_paths_are_refused(action, message):
    with pytest.raises(ZoneError, match=message):
        validate_action(action)


def test_shortcut_holds_modifiers_then_releases(monkeypatch):
    calls = []
    monkeypatch.setattr(actions, "_press_keys", calls.append)
    perform({"type": "keys", "keys": "ctrl+shift+left"}, dry_run=False)
    assert calls == [[(0x11, False), (0x10, False), (0x25, True)]]


def test_open_url_and_path_go_through_their_handlers(monkeypatch, tmp_path):
    opened = []
    monkeypatch.setattr(actions, "_open_url", opened.append)
    monkeypatch.setattr(actions, "_open_path", opened.append)
    perform({"type": "open_url", "url": "https://example.com/x"}, dry_run=False)
    perform({"type": "open", "path": r"C:\Windows\notepad.exe"}, dry_run=False)
    assert opened == ["https://example.com/x", r"C:\Windows\notepad.exe"]


def test_missing_app_fails_clearly(tmp_path):
    with pytest.raises(actions.ActionError, match="doesn't exist"):
        actions._open_path(str(tmp_path / "gone.exe"))


def test_dry_run_never_opens_anything(monkeypatch):
    monkeypatch.setattr(actions, "_open_path", lambda p: pytest.fail("opened in dry run"))
    assert perform({"type": "open", "path": r"C:\Windows\notepad.exe"}, dry_run=True).startswith("dry run")


def test_label_with_a_broken_character_is_refused():
    with pytest.raises(ZoneError, match="broken character"):
        parse_zone(element(label="\udc8f Prev"), SIZE)


def test_icons_are_checked():
    assert parse_zone(element(icon="music"), SIZE).icon == "music"
    assert parse_zone(element(), SIZE).icon is None
    with pytest.raises(ZoneError, match="unknown icon 'unicorn'"):
        parse_zone(element(icon="unicorn"), SIZE)


def test_every_element_icon_is_drawn_by_the_pages():
    from pathlib import Path

    from shadowdesk.zones import ELEMENT_ICONS

    icons_js = (Path(__file__).parent.parent / "src" / "shadowdesk" / "static" / "icons.js").read_text(encoding="utf-8")
    missing = [name for name in ELEMENT_ICONS if f"\n  {name}:" not in icons_js]
    assert missing == []


def test_media_preset_uses_icons():
    zones = media_controls(SIZE)
    assert [z.icon for z in zones] == [z.action["key"] for z in zones]
    assert all(z.w == z.h for z in zones)



def test_grip_is_in_the_top_left_corner():
    z = parse_zone(element(), SIZE)  # 200x150 at 100,100
    assert z.grip_size() == 48.0
    assert z.in_grip(110, 110) and not z.in_grip(200, 200)


def test_press_mode_round_trips(tmp_path):
    path = tmp_path / "s.json"
    save_scene(parse_scene({"press": "touch", "zones": [element()]}, SIZE), path)
    assert load_scene(path, SIZE).press == "touch"
    assert parse_scene({"zones": []}, SIZE).press == "pinch"


def test_ui_style_round_trips_and_defaults_to_wii(tmp_path):
    path = tmp_path / "s.json"
    save_scene(parse_scene({"style": "drawn", "zones": [element()]}, SIZE), path)
    assert load_scene(path, SIZE).style == "drawn"
    assert parse_scene({"zones": []}, SIZE).style == "wii"  # scenes saved before styles existed
    with pytest.raises(ZoneError, match="style must be one of"):
        parse_scene({"style": "sketchy", "zones": []}, SIZE)
