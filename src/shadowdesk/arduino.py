"""The Arduino that switches real things (lamps through a relay board).

One text line each way over USB serial: ShadowDesk sends "lamp1 toggle", the sketch in
arduino/shadowdesk_lamps answers "ok lamp1 on" (or "err ..."). The port stays open between
presses, because opening it resets most Arduinos and that takes a couple of seconds.

Only `actions.perform` sends commands, so dry run covers this like every other effect.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

BAUD = 115200
BOOT_WAIT = 4.0    # seconds an Arduino needs after the port opens (it resets) before it says "ready"
REPLY_WAIT = 1.5   # seconds to wait for "ok ..." after a command
PORT_VAR = "SHADOWDESK_ARDUINO_PORT"  # set to e.g. COM5 when auto-detection picks the wrong port
# USB vendor ids of Arduino boards and the usual clone chips (CH340, FTDI, CP210x).
ARDUINO_VIDS = {0x2341, 0x2A03, 0x1B4F, 0x1A86, 0x0403, 0x10C4}


class ArduinoError(RuntimeError):
    """The Arduino can't be reached or refused the command."""


def find_port() -> str:
    """$SHADOWDESK_ARDUINO_PORT, else the one USB serial port that looks like an Arduino."""
    if os.environ.get(PORT_VAR):
        return os.environ[PORT_VAR]
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise ArduinoError("talking to an Arduino needs pyserial (uv sync)") from exc
    found = [p for p in list_ports.comports() if p.vid in ARDUINO_VIDS or "arduino" in (p.description or "").lower()]
    if not found:
        raise ArduinoError(f"no Arduino found on USB: plug it in, or set {PORT_VAR} (for example COM5)")
    if len(found) > 1:
        names = ", ".join(p.device for p in found)
        raise ArduinoError(f"several Arduino-like ports ({names}): set {PORT_VAR} to the one to use")
    return found[0].device


def open_serial(port: str) -> Any:
    import serial

    return serial.Serial(port, BAUD, timeout=0.2)


class ArduinoLink:
    """A lazily opened serial connection that reopens itself after the cable is pulled."""

    def __init__(self, find: Callable[[], str] = find_port, opener: Callable[[str], Any] = open_serial,
                 boot_wait: float = BOOT_WAIT, reply_wait: float = REPLY_WAIT) -> None:
        self._find, self._opener = find, opener
        self.boot_wait, self.reply_wait = boot_wait, reply_wait
        self._lock = threading.Lock()
        self._port: Any = None

    def _read_line(self, deadline: float) -> str | None:
        while time.monotonic() < deadline:
            line = self._port.readline().decode("ascii", "replace").strip()
            if line:
                return line
        return None

    def _open(self) -> None:
        name = self._find()
        try:
            self._port = self._opener(name)
        except OSError as exc:  # also pyserial's SerialException
            raise ArduinoError(f"couldn't open {name}: {exc}") from exc
        deadline = time.monotonic() + self.boot_wait  # the board resets as the port opens
        while (line := self._read_line(deadline)) is not None and line != "ready":
            pass
        log.info("Arduino on %s", name)

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        if self._port is not None:
            try:
                self._port.close()
            except OSError:
                pass
        self._port = None

    def send(self, command: str) -> str:
        """Send one command line and return the Arduino's "ok ..." answer; ArduinoError otherwise."""
        with self._lock:
            if self._port is None:
                self._open()
            try:
                self._port.reset_input_buffer()
                self._port.write(command.encode("ascii") + b"\n")
                reply = self._read_line(time.monotonic() + self.reply_wait)
            except OSError as exc:  # unplugged mid-use: the next press reopens
                self._drop()
                raise ArduinoError(f"lost the Arduino: {exc}") from exc
        if reply is None:
            raise ArduinoError(f"the Arduino didn't answer {command!r} (is the sketch loaded?)")
        if not reply.startswith("ok"):
            raise ArduinoError(f"the Arduino said: {reply}")
        return reply


link = ArduinoLink()
