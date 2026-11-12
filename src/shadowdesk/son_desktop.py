"""Son on the PC desktop: a glowing light blue ring that floats along the taskbar and the tops of windows.

Run it next to the server:  uv run python -m shadowdesk.son_desktop

Click him to talk. A text box opens with the keyboard on it: hold your Wispr Flow
key and speak (Flow types what you said), or just type. He sends it to the
ShadowDesk server after a short pause, or straight away on Enter, then says the
answer out loud. Drag him to move him; right-click for more.

The conversation and the tools live in the server (POST /api/assistant), so he
answers exactly like the wall's Son tile does.
"""

import argparse
import ctypes
import json
import math
import sys
import time
from ctypes import wintypes

from PySide6.QtCore import (QByteArray, QEasingCurve, QObject, QPoint, QPointF, QPropertyAnimation, QRect, Qt,
                            QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QBrush, QColor, QConicalGradient, QGuiApplication, QPainter, QPen,
                           QRadialGradient, QRegion)
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtTextToSpeech import QTextToSpeech
from PySide6.QtWidgets import (QApplication, QFrame, QGraphicsOpacityEffect, QLabel, QLineEdit, QMenu,
                               QVBoxLayout, QWidget)

from shadowdesk.pet import Body, Brain, Ledge, Rect, ledges
from shadowdesk.ring import Look
from shadowdesk.son_voice import Voice

RING_R, RING_W = 22, 6            # the ring's resting radius and line width
HOVER = 7                         # he floats this far above what he stands on
RING_BOX = 132                    # room round the ring for its glow and the listening ripples
BELOW = RING_BOX // 2 - RING_R - RING_W // 2 - HOVER  # how far his window hangs below his "feet"
HALF_WIDTH = RING_R + RING_W // 2
WIN_W, WIN_H = 320, 240 + BELOW   # his window: the ring at the bottom, room for a bubble above
SEND_AFTER_MS = 1400              # quiet typing for this long sends it (Flow types it all at once)
FPS = 60
FADE_MS = 160                     # the bubble fades in and out


# ---- the real windows on the desktop (Windows only) ----

class _Rect(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


def desktop_windows(skip: int) -> list[Rect]:
    """Visible top-level app windows, front to back, in physical pixels."""
    if sys.platform != "win32":
        return []
    user32, dwm = ctypes.windll.user32, ctypes.windll.dwmapi
    found: list[Rect] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        if hwnd == skip or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        if user32.GetWindowLongW(hwnd, -20) & 0x80:  # WS_EX_TOOLWINDOW: popups, not app windows
            return True
        if user32.GetWindowTextLengthW(hwnd) == 0:
            return True
        cloaked = wintypes.DWORD()
        dwm.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))  # DWMWA_CLOAKED
        if cloaked.value:  # hidden store apps and windows on other virtual desktops
            return True
        r = _Rect()
        # the visible frame, without the invisible resize border GetWindowRect includes
        if dwm.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(r), ctypes.sizeof(r)) != 0:
            user32.GetWindowRect(hwnd, ctypes.byref(r))
        if r.right - r.left >= 100 and r.bottom - r.top >= 60:
            found.append((r.left, r.top, r.right, r.bottom))
        return True

    user32.EnumWindows(each, 0)
    return found


def to_logical(rect: Rect, screen) -> Rect | None:
    """A physical-pixel rectangle in Qt's logical pixels, if it is on this screen.

    Qt keeps each screen's top-left corner in physical pixels and scales from there."""
    g, dpr = screen.geometry(), screen.devicePixelRatio()
    ox, oy = g.x(), g.y()
    native = (ox, oy, ox + g.width() * dpr, oy + g.height() * dpr)
    l, t, r, b = rect
    if r <= native[0] or l >= native[2] or b <= native[1] or t >= native[3]:
        return None
    return (ox + (l - ox) / dpr, oy + (t - oy) / dpr, ox + (r - ox) / dpr, oy + (b - oy) / dpr)


# ---- the window that is Son ----

class _Bridge(QObject):
    """Carries the voice thread's news to the UI thread."""
    changed = Signal(str, str)



class Ring(QWidget):
    """Son himself: a ring of light blue light, floating just above whatever he stands on.

    The ring's look comes from ring.Look; this widget adds what only the desktop has:
    gravity (stretched as he falls, squashed as he lands), a glint that rolls round as
    he travels, a soft float, and a pool of light on the ledge below him.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedSize(RING_BOX, RING_BOX)
        self.look = Look()
        self.hover = 0.0        # px above his resting float height
        self.roll = -2.4        # radians: where the glint sits on the ring
        self.stretch, self.stretch_v = 1.0, 0.0  # >1 tall and thin, <1 squashed
        self.grounded = 1.0     # eased 0 (in the air) .. 1 (standing): the pool of light under him

    def step(self, dt: float, vy: float, standing: bool, moved: float, walking: bool) -> None:
        self.look.step(dt)
        t = self.look.clock
        self.hover = 2.5 * math.sin(t * 1.7) + (1.5 * abs(math.sin(t * 7)) if walking else 0.0)
        self.roll += moved / RING_R if standing else dt * 0.6  # rolls like a wheel along a ledge
        want = 1.0 if standing else 1 + min(abs(vy) / 2500, 0.14)
        self.stretch_v += (want - self.stretch) * 220 * dt
        self.stretch_v *= math.exp(-12 * dt)
        self.stretch += self.stretch_v * dt
        self.grounded += ((1.0 if standing else 0.0) - self.grounded) * (1 - math.exp(-10 * dt))
        self.update()

    def land(self, speed: float) -> None:
        """He hit a ledge at this many px/s: a squash that springs back."""
        self.stretch_v -= min(speed / 300, 4.0)

    def paintEvent(self, _) -> None:
        lk = self.look
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        rgb, a = lk.color(), lk.brightness()
        r, w = RING_R * lk.size(), RING_W * lk.width()
        cx, cy = self.width() / 2, self.height() / 2 - self.hover

        def tint(alpha: float, base: tuple[int, int, int] = rgb) -> QColor:
            return QColor(*base, max(0, min(255, int(alpha))))

        # a pool of light on the ledge under him
        foot = self.height() / 2 + RING_R + RING_W / 2 + HOVER
        pool = QRadialGradient(0, 0, 1)
        pool.setColorAt(0, tint(110 * a * self.grounded))
        pool.setColorAt(1, tint(0))
        p.save()
        p.translate(cx, foot)
        p.scale(RING_R * 1.4, RING_R * 0.3)
        p.setBrush(QBrush(pool))
        p.drawEllipse(QPointF(0, 0), 1, 1)
        p.restore()

        # listening: rings of light spreading out
        p.setBrush(Qt.BrushStyle.NoBrush)
        for far, op in lk.ripples():
            p.setPen(QPen(tint(170 * op), 1.2 + 2.2 * (1 - far)))
            rr = r + far * RING_R * 1.1
            p.drawEllipse(QPointF(cx, cy), rr, rr)

        p.translate(cx, cy)
        p.scale(1 / math.sqrt(self.stretch), self.stretch)  # squash and stretch keep his size

        # the halo: brightest on the ring, fading inside and out
        reach = 10 + 10 * a
        outer = r + reach
        halo = QRadialGradient(0, 0, outer)
        halo.setColorAt(0, tint(0))
        halo.setColorAt(max(0.0, (r - reach * 0.7) / outer), tint(0))
        halo.setColorAt(r / outer, tint(150 * a))
        halo.setColorAt(1, tint(0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(0, 0), outer, outer)

        # the ring and its bright core
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(tint(235), w))
        p.drawEllipse(QPointF(0, 0), r, r)
        p.setPen(QPen(tint(150 + 60 * a, (255, 255, 255)), w * 0.35))
        p.drawEllipse(QPointF(0, 0), r, r)

        # thinking: a bright comet chasing round
        if lk.arc > 0.01:
            comet = QConicalGradient(0, 0, -math.degrees(lk.orbit))
            comet.setColorAt(0, tint(255 * lk.arc, (255, 255, 255)))
            comet.setColorAt(0.28, tint(0, (255, 255, 255)))
            comet.setColorAt(1, tint(0, (255, 255, 255)))
            p.setPen(QPen(QBrush(comet), w * 1.15))
            p.drawEllipse(QPointF(0, 0), r, r)

        # a glint that rolls round with him
        gx, gy = r * math.cos(self.roll), r * math.sin(self.roll)
        glint = QRadialGradient(gx, gy, w * 1.3)
        glint.setColorAt(0, tint(230, (255, 255, 255)))
        glint.setColorAt(1, tint(0, (255, 255, 255)))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glint))
        p.drawEllipse(QPointF(gx, gy), w * 1.3, w * 1.3)


class Son(QWidget):
    def __init__(self, server: str) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(WIN_W, WIN_H)
        self.server = server.rstrip("/")
        self.net = QNetworkAccessManager(self)
        self.tts = QTextToSpeech(self)  # speaks typed answers; LiveKit conversations bring their own voice
        self.tts.stateChanged.connect(self._voice_changed)

        # the speech bubble: what he heard or said, and the box Wispr Flow types into
        self.bubble = QFrame(self)
        self.bubble.setObjectName("bubble")
        self.bubble.setStyleSheet(
            "#bubble { background: rgba(255,255,255,245); border: 1px solid #cdd6e2; border-radius: 14px; }"
            "QLabel { color: #2a3340; font: 14px 'Segoe UI'; }"
            "QLineEdit { border: 1px solid #b9c6d6; border-radius: 8px; padding: 5px 8px; font: 14px 'Segoe UI';"
            " background: white; color: #1f2733; }")
        lay = QVBoxLayout(self.bubble)
        lay.setContentsMargins(12, 10, 12, 10)
        self.text = QLabel(self.bubble)
        self.text.setWordWrap(True)
        self.box = QLineEdit(self.bubble)
        self.box.setPlaceholderText("Hold your Wispr Flow key and talk, or type")
        self.box.textChanged.connect(self._typed)  # typed or pasted (Flow pastes)
        self.box.returnPressed.connect(self._send)
        lay.addWidget(self.text)
        lay.addWidget(self.box)
        self.bubble.hide()
        self.fade = QGraphicsOpacityEffect(self.bubble, opacity=0.0)
        self.bubble.setGraphicsEffect(self.fade)
        self.fading = QPropertyAnimation(self.fade, b"opacity", self, duration=FADE_MS,
                                         easingCurve=QEasingCurve(QEasingCurve.Type.OutCubic))
        self.fading.finished.connect(self._faded)

        self.ring = Ring(self)
        self.ring.move((WIN_W - RING_BOX) // 2, WIN_H - RING_BOX)
        self.tts.sayingWord.connect(lambda *_: self.ring.look.word())  # throbs with each word, where the engine says

        self.send_timer = QTimer(self, singleShot=True, interval=SEND_AFTER_MS, timeout=self._send)
        self.hide_timer = QTimer(self, singleShot=True, timeout=self._hide_bubble)

        screen = QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        self.screen_ = screen
        self.area: Rect = (area.left(), area.top(), area.right(), area.bottom())
        self.body = Body(x=area.left() + area.width() * 0.8, y=area.top() + 40)
        self.brain = Brain()
        self.brain.poke(time.monotonic())
        self.floor: list[Ledge] = [Ledge(self.area[0], self.area[2], self.area[3])]
        self.state = "idle"     # what he's doing for the owner: idle, listening, thinking, speaking, happy, error
        self.held: QPointF | None = None
        self.press_at: QPoint | None = None
        self.last = time.monotonic()
        self.typing = False     # a typed (Wispr Flow) question is open or on its way

        # his ears: the wake word and LiveKit conversations, on their own thread
        self.bridge = _Bridge()
        self.bridge.changed.connect(self._voice_state)
        self.voice = Voice(self.bridge.changed.emit)
        self.voice.start()

        frame = QTimer(self, interval=1000 // FPS, timeout=self._tick)
        frame.setTimerType(Qt.TimerType.PreciseTimer)  # even frames: coarse timers stutter
        frame.start()
        QTimer(self, interval=400, timeout=self._look_around).start()
        self._look_around()
        self._place()

    # ---- the world ----

    def _look_around(self) -> None:
        """Re-read the windows he can stand on, on the screen he's on."""
        here = QGuiApplication.screenAt(QPoint(int(self.body.x), int(self.body.y) - 5)) or self.screen_
        self.screen_ = here
        a = here.availableGeometry()
        self.area = (a.left(), a.top(), a.right(), a.bottom())
        rects = [lr for r in desktop_windows(int(self.winId())) if (lr := to_logical(r, here)) is not None]
        self.floor = ledges(rects, self.area)

    def _tick(self) -> None:
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.05), now
        x0, vy0, airborne = self.body.x, self.body.vy, self.body.on is None
        if self.held is None:
            busy = self.state != "idle"
            if not busy:
                self.brain.think(now, self.body)
            else:
                self.body.stop()
            self.body.step(dt, self.floor, self.area, HALF_WIDTH)
            if airborne and self.body.on is not None and vy0 > 150:
                self.ring.land(vy0)
        standing = self.body.on is not None and self.held is None
        self.ring.look.set(self._mood())
        self.ring.step(dt, self.body.vy, standing, self.body.x - x0, standing and abs(self.body.vx) > 1)
        self._place()

    def _mood(self) -> str:
        """What the ring shows: what he's doing for the owner first, then his own idle life."""
        if self.held is not None:
            return "held"
        if self.state != "idle":
            return self.state
        return "sleep" if self.brain.mood == "sleep" else "idle"

    def _place(self) -> None:
        self.move(int(self.body.x - WIN_W / 2), int(self.body.y + BELOW - WIN_H))

    # ---- clicking and dragging ----

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self._ring_area().contains(e.position().toPoint()):
            self.press_at = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e) -> None:
        if self.press_at is None:
            return
        pos = e.globalPosition()
        if self.held is None and (pos.toPoint() - self.press_at).manhattanLength() > 6:
            self.held = pos
            self.brain.poke(time.monotonic())
        if self.held is not None:  # carried: his feet hang just below the pointer
            self.body.x, self.body.y = pos.x(), pos.y() + RING_R + RING_W / 2 + HOVER
            self.body.vx = self.body.vy = 0.0
            self.body.on = None

    def mouseReleaseEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton or self.press_at is None:
            return
        if self.held is not None:
            self.held = None  # let go: he drops
            self._look_around()
        else:
            self._clicked()
        self.press_at = None

    def _clicked(self) -> None:
        """A click talks to him by voice (no wake word needed), or hangs up; without LiveKit, it types."""
        if not self.voice.running:
            self.listen()
        elif self.voice.in_conversation:
            self.voice.hang_up()
        else:
            self.brain.poke(time.monotonic())
            self.voice.talk_now()

    def contextMenuEvent(self, e) -> None:
        menu = QMenu(self)
        if self.voice.in_conversation:
            menu.addAction(QAction("Hang up", menu, triggered=self.voice.hang_up))
        elif self.voice.running:
            menu.addAction(QAction("Talk to Son", menu, triggered=self.voice.talk_now))
        menu.addAction(QAction("Type to Son (Wispr Flow)", menu, triggered=self.listen))
        sleeping = self.brain.mood == "sleep"
        menu.addAction(QAction("Wake up" if sleeping else "Take a nap", menu,
                               triggered=lambda: self.brain.poke(time.monotonic()) if sleeping else self._nap()))
        menu.addAction(QAction("Forget the conversation", menu, triggered=self._forget))
        menu.addSeparator()
        menu.addAction(QAction("Quit Son", menu, triggered=QApplication.quit))
        menu.exec(e.globalPos())

    def _nap(self) -> None:
        self.brain.mood = "sleep"

    # ---- talking ----

    def listen(self) -> None:
        """Open the box for Wispr Flow (or typing) and put the keyboard on it."""
        if self.voice.in_conversation:
            self.voice.hang_up()  # one conversation at a time
        self.tts.stop()
        self.brain.poke(time.monotonic())
        self.state = "listening"
        self.typing = True
        self.hide_timer.stop()
        self.text.setText("I'm listening…")
        self.box.clear()
        self.box.show()
        self._show_bubble()
        self.activateWindow()
        self.raise_()
        self.box.setFocus()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape and self.state == "listening":
            self.send_timer.stop()
            self.state = "idle"
            self.typing = False
            self._hide_bubble()

    def _typed(self, _=None) -> None:
        if self.state == "listening" and self.box.text().strip():
            self.send_timer.start()

    def _send(self) -> None:
        said = self.box.text().strip()
        if self.state != "listening" or not said:
            return
        self.send_timer.stop()
        self.state = "thinking"
        self.box.hide()
        self.text.setText(f"“{said}”")
        self._show_bubble()
        req = QNetworkRequest(QUrl(self.server + "/api/assistant"))
        req.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        req.setTransferTimeout(60_000)
        reply = self.net.post(req, QByteArray(json.dumps({"text": said}).encode()))
        reply.finished.connect(lambda: self._answered(reply))

    def _answered(self, reply: QNetworkReply) -> None:
        reply.deleteLater()
        raw = bytes(reply.readAll().data())
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {}
        if reply.error() == QNetworkReply.NetworkError.ConnectionRefusedError:
            return self._trouble(f"ShadowDesk isn't running at {self.server}")
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if status != 200:
            return self._trouble(body.get("detail") or reply.errorString())
        self.state = "speaking"
        self.text.setText(body.get("reply", ""))
        self._show_bubble()
        self.tts.say(body.get("reply", ""))
        if self.tts.state() == QTextToSpeech.State.Error:  # no voice on this PC: just show it
            self._done_speaking()

    def _voice_state(self, state: str, detail: str) -> None:
        """What the voice thread says he's doing (wake word heard, LiveKit listening, talking...)."""
        if self.typing:
            return  # a typed question is in progress; it owns his face for now
        self.brain.poke(time.monotonic())
        if state == "error":
            return self._trouble(detail)
        self.state = state
        if state == "idle" and self.bubble.isVisible() and not self.hide_timer.isActive():
            self._hide_bubble()

    def _trouble(self, message: str) -> None:
        self.state = "error"
        self.text.setText(message)
        self._show_bubble()
        self.hide_timer.start(8000)

    def _voice_changed(self, st) -> None:
        if st in (QTextToSpeech.State.Ready, QTextToSpeech.State.Error) and self.state == "speaking":
            self._done_speaking()

    def _done_speaking(self) -> None:
        self.state = "happy"
        self.hide_timer.start(5000)

    def _forget(self) -> None:
        self.net.post(QNetworkRequest(QUrl(self.server + "/api/assistant/forget")), QByteArray())

    # ---- the bubble ----

    def _show_bubble(self) -> None:
        self.bubble.setFixedWidth(WIN_W - 20)
        self.bubble.adjustSize()
        top = WIN_H - RING_BOX // 2 - RING_R - 18   # just above the ring, clear of his glow
        h = min(self.bubble.sizeHint().height(), top)
        self.bubble.setGeometry(10, top - h, WIN_W - 20, h)
        if not self.bubble.isVisible() or self.fading.endValue() == 0.0:
            self.bubble.show()
            self._fade_to(1.0)
        self._mask()

    def _hide_bubble(self) -> None:
        if self.state != "listening":
            self.state = "idle"
            self.typing = False
        if self.bubble.isVisible():
            self._fade_to(0.0)

    def _fade_to(self, opacity: float) -> None:
        self.fading.stop()
        self.fading.setStartValue(self.fade.opacity())
        self.fading.setEndValue(opacity)
        self.fading.start()

    def _faded(self) -> None:
        if self.fading.endValue() == 0.0:
            self.bubble.hide()  # gone once it has faded out, so clicks fall through again
            self._mask()

    def _ring_area(self) -> QRect:
        c = self.ring.geometry().center()
        k = RING_R + RING_W + 6
        return QRect(c.x() - k, c.y() - k, 2 * k, 2 * k)

    def _mask(self) -> None:
        """Only Son and his bubble take clicks; the rest of the window lets them through."""
        region = QRegion(self._ring_area(), QRegion.RegionType.Ellipse)
        if self.bubble.isVisible():
            region = region.united(QRegion(self.bubble.geometry()))
        self.setMask(region)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self._mask()


def main() -> None:
    parser = argparse.ArgumentParser(prog="son", description="Son, ShadowDesk's assistant, on your desktop.")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="where ShadowDesk is running")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(True)
    son = Son(args.server)
    son.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
