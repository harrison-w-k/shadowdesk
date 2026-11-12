"""Son's ears on this PC: a free local wake word that opens a LiveKit conversation.

The microphone is always on, but only a small wake word model on this computer
hears it. When it hears the wake phrase (or Son is clicked), Son joins a fresh
LiveKit room with echo-cancelled mic and the speakers, and LiveKit sends the
voice agent (son_agent.py) to talk. The agent hangs up after a few quiet
seconds, so the cloud only hears (and bills) actual conversations.

It runs on a thread of its own with its own asyncio loop; it reports what Son is
doing through `on_state(state, detail)` from that thread.
"""

import asyncio
import logging
import os
import queue
import threading
import uuid
from collections.abc import Callable

import numpy as np

log = logging.getLogger("son.voice")

AGENT_NAME = "son"                  # matches son_agent.py
WAKE_PHRASE = "hey_jarvis"          # a built-in openWakeWord model until a "hey Son" one is trained
WAKE_THRESHOLD = 0.5
WAKE_RATE, WAKE_CHUNK = 16000, 1280  # what the wake model wants: 80 ms of 16 kHz mono
LONGEST_CONVERSATION = 300.0         # seconds: a hard stop, whatever happens
AGENT_STATES = {"listening": "listening", "thinking": "thinking", "speaking": "speaking",
                "initializing": "thinking", "idle": "listening"}


class VoiceError(RuntimeError):
    """Son can't use LiveKit (missing settings, can't connect)."""


def livekit_settings() -> tuple[str, str, str]:
    """LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET from the environment or .env.local."""
    from dotenv import load_dotenv

    load_dotenv(".env.local")
    names = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    values = [os.environ.get(n, "").strip() for n in names]
    missing = [n for n, v in zip(names, values) if not v]
    if missing:
        raise VoiceError(f"LiveKit isn't set up: {', '.join(missing)} missing from .env.local")
    return values[0], values[1], values[2]


def room_token(key: str, secret: str, room: str, identity: str = "owner") -> str:
    """A token to join `room` that also sends the Son agent there when the room is created."""
    from livekit import api

    return (api.AccessToken(key, secret)
            .with_identity(identity)
            .with_name("Owner")
            .with_grants(api.VideoGrants(room_join=True, room=room))
            .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)]))
            .to_jwt())


class WakeWord:
    """openWakeWord on 80 ms chunks of 16 kHz audio."""

    def __init__(self, phrase: str = WAKE_PHRASE, threshold: float = WAKE_THRESHOLD) -> None:
        import openwakeword

        self.model = openwakeword.Model(wakeword_model_paths=[openwakeword.models[phrase]["model_path"]])
        self.threshold = threshold

    def heard(self, chunk: np.ndarray) -> bool:
        scores = self.model.predict(chunk)
        return max(scores.values(), default=0.0) >= self.threshold

    def reset(self) -> None:
        self.model.reset()


class Voice:
    def __init__(self, on_state: Callable[[str, str], None]) -> None:
        self.on_state = on_state
        self.loop: asyncio.AbstractEventLoop | None = None
        self._talk: asyncio.Event | None = None
        self._hang_up: asyncio.Event | None = None
        self._mic: queue.Queue[np.ndarray] = queue.Queue(maxsize=50)
        self.in_conversation = False
        self.running = True     # False once the ears have stopped for good

    # ---- called from the UI thread ----

    def start(self) -> None:
        threading.Thread(target=self._run, name="son-voice", daemon=True).start()

    def talk_now(self) -> None:
        """Start a conversation without the wake word (Son was clicked)."""
        if self.loop and self._talk:
            self.loop.call_soon_threadsafe(self._talk.set)

    def hang_up(self) -> None:
        if self.loop and self._hang_up:
            self.loop.call_soon_threadsafe(self._hang_up.set)

    # ---- the voice thread ----

    def _run(self) -> None:
        self.loop = asyncio.new_event_loop()
        try:
            self.loop.run_until_complete(self._main())
        except VoiceError as exc:
            self.running = False
            self.on_state("error", str(exc))
        except Exception as exc:  # keep Son on the desktop even if his ears break
            log.exception("voice stopped")
            self.running = False
            self.on_state("error", f"Son's ears stopped: {exc}")

    async def _main(self) -> None:
        import sounddevice as sd

        settings = livekit_settings()
        self._talk, self._hang_up = asyncio.Event(), asyncio.Event()
        wake = await asyncio.to_thread(WakeWord)

        def mic(indata, _frames, _time, _status) -> None:
            if self.in_conversation:
                return  # LiveKit has the mic now
            try:
                self._mic.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        with sd.InputStream(samplerate=WAKE_RATE, channels=1, dtype="int16", blocksize=WAKE_CHUNK, callback=mic):
            self.on_state("idle", "")
            while True:
                heard = await self._wait_for_wake(wake)
                log.info("starting a conversation (%s)", heard)
                self.in_conversation = True
                try:
                    await self._conversation(*settings)
                except VoiceError as exc:
                    self.on_state("error", str(exc))
                    await asyncio.sleep(3)
                finally:
                    self.in_conversation = False
                    self._drain()
                    wake.reset()
                    self._talk.clear()
                    self._hang_up.clear()
                self.on_state("idle", "")

    async def _wait_for_wake(self, wake: WakeWord) -> str:
        while not self._talk.is_set():
            try:
                chunk = await asyncio.to_thread(self._mic.get, True, 0.2)
            except queue.Empty:
                continue
            if len(chunk) == WAKE_CHUNK and wake.heard(chunk):
                return "wake word"
        return "clicked"

    def _drain(self) -> None:
        while not self._mic.empty():
            self._mic.get_nowait()

    async def _conversation(self, url: str, key: str, secret: str) -> None:
        from livekit import rtc

        self.on_state("thinking", "")  # connecting; he says "Yeah?" when ready
        room = rtc.Room()
        over = asyncio.Event()
        devices = rtc.MediaDevices()
        mic = player = None

        def agent_state(changed: dict, participant) -> None:
            state = AGENT_STATES.get(changed.get("lk.agent.state", ""))
            if state and participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                self.on_state(state, "")

        def subscribed(track, _publication, _participant) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO and player is not None:
                asyncio.ensure_future(player.add_track(track))

        def left(participant) -> None:
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                over.set()  # the agent hung up

        room.on("participant_attributes_changed", agent_state)
        room.on("track_subscribed", subscribed)
        room.on("participant_disconnected", left)
        room.on("disconnected", lambda _reason: over.set())
        try:
            mic = devices.open_input(enable_aec=True)  # echo cancellation: he mustn't hear himself
            player = devices.open_output()             # feeds the same canceller what he says
            await player.start()
            name = f"son-{uuid.uuid4().hex[:10]}"     # a new room each time, so the agent is sent each time
            try:
                await room.connect(url, room_token(key, secret, name))
            except Exception as exc:
                raise VoiceError(f"can't reach LiveKit: {exc}") from exc
            track = rtc.LocalAudioTrack.create_audio_track("microphone", mic.source)
            await room.local_participant.publish_track(
                track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
            waits = [asyncio.ensure_future(over.wait()), asyncio.ensure_future(self._hang_up.wait())]
            done, pending = await asyncio.wait(waits, timeout=LONGEST_CONVERSATION,
                                               return_when=asyncio.FIRST_COMPLETED)
            for w in pending:
                w.cancel()
        finally:
            await room.disconnect()
            if mic is not None:
                await mic.aclose()
            if player is not None:
                await player.aclose()
