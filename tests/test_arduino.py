import pytest

from shadowdesk import arduino
from shadowdesk.actions import ActionError, perform
from shadowdesk.arduino import ArduinoError, ArduinoLink
from shadowdesk.zones import ZoneError, validate_action


class FakeBoard:
    """A serial port with the lamps sketch on the other end."""

    def __init__(self, port="COM9", boot=("noise", "ready"), silent=False, fail_write=False):
        self.port, self.silent, self.fail_write = port, silent, fail_write
        self.lamps: dict[str, bool] = {}
        self.out: list[bytes] = [(line + "\n").encode() for line in boot]
        self.written: list[str] = []
        self.closed = False

    def reset_input_buffer(self):
        self.out.clear()

    def write(self, data):
        if self.fail_write:
            raise OSError("device disconnected")
        text = data.decode().strip()
        self.written.append(text)
        name, _, verb = text.partition(" ")
        if self.silent:
            return
        if name not in ("lamp1", "lamp2") or verb not in ("on", "off", "toggle"):
            self.out.append(b"err unknown name\n")
            return
        self.lamps[name] = {"on": True, "off": False, "toggle": not self.lamps.get(name, False)}[verb]
        self.out.append(f"ok {name} {'on' if self.lamps[name] else 'off'}\n".encode())

    def readline(self):
        return self.out.pop(0) if self.out else b""

    def close(self):
        self.closed = True


def link_to(board, opened=None):
    def opener(port):
        if opened is not None:
            opened.append(port)
        return board

    return ArduinoLink(find=lambda: board.port, opener=opener, boot_wait=0.3, reply_wait=0.3)


def test_toggling_a_lamp_waits_for_the_board_then_answers():
    board, opened = FakeBoard(), []
    link = link_to(board, opened)
    assert link.send("lamp1 toggle") == "ok lamp1 on"
    assert link.send("lamp1 toggle") == "ok lamp1 off"
    assert opened == ["COM9"]  # one open: reopening would reset the board
    assert board.written == ["lamp1 toggle", "lamp1 toggle"]


def test_a_refusal_from_the_board_is_an_error():
    with pytest.raises(ArduinoError, match="err unknown name"):
        link_to(FakeBoard()).send("lamp9 on")


def test_a_silent_board_is_reported():
    with pytest.raises(ArduinoError, match="didn't answer"):
        link_to(FakeBoard(silent=True)).send("lamp1 on")


def test_an_unplugged_cable_is_reported_and_the_next_press_reopens():
    board, opened = FakeBoard(fail_write=True), []
    link = link_to(board, opened)
    with pytest.raises(ArduinoError, match="lost the Arduino"):
        link.send("lamp1 on")
    assert board.closed
    board.fail_write = False
    assert link.send("lamp1 on") == "ok lamp1 on"
    assert opened == ["COM9", "COM9"]


def test_a_missing_board_says_how_to_fix_it(monkeypatch):
    monkeypatch.delenv(arduino.PORT_VAR, raising=False)
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: [])
    with pytest.raises(ArduinoError, match="no Arduino found"):
        arduino.find_port()


def test_the_port_can_be_chosen(monkeypatch):
    monkeypatch.setenv(arduino.PORT_VAR, "COM5")
    assert arduino.find_port() == "COM5"


@pytest.mark.parametrize("bad", ["lamp1", "lamp1 blink", "LAMP 1 on", "lamp1 on; rm", "", None, "1lamp on"])
def test_only_name_and_on_off_toggle_are_accepted(bad):
    with pytest.raises(ZoneError, match="name and on, off or toggle"):
        validate_action({"type": "arduino", "command": bad})


def test_commands_are_tidied():
    assert validate_action({"type": "arduino", "command": " Lamp1 Toggle "}) == {"type": "arduino", "command": "lamp1 toggle"}


def test_the_action_goes_through_perform(monkeypatch):
    board = FakeBoard()
    monkeypatch.setattr(arduino, "link", link_to(board))
    assert perform({"type": "arduino", "command": "lamp2 on"}, dry_run=False) == "Arduino lamp2 on (ok lamp2 on)"
    assert perform({"type": "arduino", "command": "lamp2 off"}, dry_run=True) == "dry run: Arduino lamp2 off"
    assert board.written == ["lamp2 on"]  # dry run sent nothing


def test_a_failing_board_surfaces_as_an_action_error(monkeypatch):
    monkeypatch.setattr(arduino, "link", link_to(FakeBoard(silent=True)))
    with pytest.raises(ActionError, match="didn't answer"):
        perform({"type": "arduino", "command": "lamp1 on"}, dry_run=False)
