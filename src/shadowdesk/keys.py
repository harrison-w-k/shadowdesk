"""Keyboard shortcuts like "ctrl+shift+m": parsing, and the Windows key codes.

Used to validate a shortcut when an element is saved (zones.py) and to press
it (actions.py).
"""

import string


class ShortcutError(ValueError):
    """A shortcut string can't be understood."""


MODIFIERS = {"ctrl": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B}

KEYS: dict[str, int] = {
    "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "space": 0x20, "backspace": 0x08,
    "delete": 0x2E, "insert": 0x2D, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "printscreen": 0x2C,
    "comma": 0xBC, "period": 0xBE, "minus": 0xBD, "equals": 0xBB, "slash": 0xBF, "backslash": 0xDC,
    "semicolon": 0xBA, "quote": 0xDE, "bracketleft": 0xDB, "bracketright": 0xDD, "backquote": 0xC0,
    **{c: ord(c.upper()) for c in string.ascii_lowercase},
    **{d: ord(d) for d in string.digits},
    **{f"f{n}": 0x6F + n for n in range(1, 25)},
}

# Keys Windows wants flagged as "extended" (the separate navigation cluster).
EXTENDED = {"delete", "insert", "home", "end", "pageup", "pagedown", "left", "up", "right", "down",
            "printscreen", "win"}

ALIASES = {
    "control": "ctrl", "ctl": "ctrl", "windows": "win", "meta": "win", "cmd": "win", "super": "win",
    "option": "alt", "return": "enter", "escape": "esc", "del": "delete", "ins": "insert",
    "pgup": "pageup", "pgdn": "pagedown", "arrowleft": "left", "arrowright": "right",
    "arrowup": "up", "arrowdown": "down", ",": "comma", ".": "period", "-": "minus", "=": "equals",
    "/": "slash", ";": "semicolon", "'": "quote", "[": "bracketleft", "]": "bracketright", "`": "backquote",
}


def parse_shortcut(text: object) -> list[str]:
    """"Ctrl + Shift + M" -> ["ctrl", "shift", "m"]: modifiers first, then one key."""
    if not isinstance(text, str) or not text.strip():
        raise ShortcutError('a shortcut must be text like "ctrl+shift+m"')
    parts = [p.strip().lower() for p in text.replace(" ", "").split("+")]
    if any(not p for p in parts):
        raise ShortcutError(f"{text!r} has an empty part; write keys joined by '+', like ctrl+shift+m")
    names = [ALIASES.get(p, p) for p in parts]
    *mods, key = names
    for m in mods:
        if m not in MODIFIERS:
            raise ShortcutError(f"{m!r} in {text!r} isn't a modifier; only ctrl, shift, alt and win go before the key")
    if len(set(mods)) != len(mods):
        raise ShortcutError(f"{text!r} repeats a modifier")
    if key in MODIFIERS:
        raise ShortcutError(f"{text!r} needs a key after the modifiers, like ctrl+shift+m")
    if key not in KEYS:
        raise ShortcutError(f"unknown key {key!r} in {text!r}")
    return names


def format_shortcut(names: list[str]) -> str:
    return "+".join(names)


def key_code(name: str) -> int:
    return MODIFIERS.get(name) or KEYS[name]
