"""Son's LiveKit voice: the pieces that run without LiveKit, a microphone or the network."""

import numpy as np
import pytest
from livekit import api

from shadowdesk import son_agent, son_voice
from shadowdesk.server import create_app
from shadowdesk.son_voice import VoiceError, WakeWord, livekit_settings, room_token
from tests.test_server import local_client


def test_the_room_token_sends_the_son_agent_to_that_room():
    claims = api.TokenVerifier("APIkey", "s" * 32).verify(room_token("APIkey", "s" * 32, "son-abc"))
    assert claims.video.room == "son-abc" and claims.video.room_join
    assert [a.agent_name for a in claims.room_config.agents] == [son_agent.AGENT_NAME]


def test_missing_livekit_settings_are_named(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env.local here
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    with pytest.raises(VoiceError, match="LIVEKIT_API_KEY, LIVEKIT_API_SECRET"):
        livekit_settings()


def test_the_wake_word_ignores_silence():
    wake = WakeWord()
    assert not any(wake.heard(np.zeros(son_voice.WAKE_CHUNK, np.int16)) for _ in range(30))


def test_claude_runs_without_thinking_at_low_effort(monkeypatch):
    seen = {}

    def parent_chat(self, *, extra_kwargs=None, **kwargs):
        seen.update(extra_kwargs)

    monkeypatch.setattr(son_agent.anthropic.LLM, "chat", parent_chat)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    claude = son_agent.QuickClaude(model="claude-haiku-5-5", client=son_agent.claude_client())
    claude.chat(chat_ctx=None)
    assert seen == {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}


def test_list_results_reach_claude_as_text_not_content_blocks():
    assert son_agent.safe_output('[{"name": "Mute"}]') == '{"items": [{"name": "Mute"}]}'
    assert son_agent.safe_output('{"temp": 20}') == '{"temp": 20}'
    assert son_agent.safe_output("dry run: media key mute") == "dry run: media key mute"


def test_the_server_lends_its_tools_to_the_voice_agent(camera, tmp_path):
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True)
    with local_client(app) as c:
        tools = {t["name"]: t for t in c.get("/api/assistant/tools").json()}
        assert {"get_weather", "press_media_key", "switch_scene"} <= set(tools)
        assert tools["press_media_key"]["parameters"]["required"] == ["key"]
        r = c.post("/api/assistant/tools/press_media_key", json={"key": "next"}).json()
        assert r == {"ok": True, "result": "dry run: media key next"}
        assert c.post("/api/assistant/tools/format_disk", json={}).json()["ok"] is False
        assert c.post("/api/assistant/tools/press_media_key", json={"key": "next", "x": 1}).json()["ok"] is False
        assert {"search_web", "open_website", "list_elements", "press_element"} <= set(tools)


def test_son_presses_wall_elements_by_name_and_opens_only_web_addresses(camera, tmp_path):
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True)
    with local_client(app) as c:
        scene = c.get("/api/scene").json()
        scene["zones"] = [{"id": "spot", "label": "Spotify", "x": 100, "y": 100, "w": 200, "h": 200,
                           "action": {"type": "open_url", "url": "https://open.spotify.com"}}]
        assert c.put("/api/scene", json=scene).status_code == 200
        listed = c.post("/api/assistant/tools/list_elements", json={}).json()
        assert listed["ok"] and "Spotify" in listed["result"]
        pressed = c.post("/api/assistant/tools/press_element", json={"name": "spotify"}).json()
        assert pressed == {"ok": True, "result": "dry run: open https://open.spotify.com"}
        missing = c.post("/api/assistant/tools/press_element", json={"name": "rocket"}).json()
        assert not missing["ok"] and "the elements are: Spotify" in missing["result"]
        bad = c.post("/api/assistant/tools/open_website", json={"url": "file:///C:/Windows"}).json()
        assert not bad["ok"] and "http" in bad["result"]


def test_web_search_answers_with_text_and_says_when_it_finds_nothing():
    import asyncio
    from types import SimpleNamespace as NS

    from shadowdesk.assistant import Assistant, ToolError

    class Fake:
        def __init__(self, *responses):
            self.responses, self.calls = list(responses), []
            self.messages = NS(create=self.create)

        async def create(self, **kw):
            self.calls.append(kw)
            return self.responses.pop(0)

    found = Fake(NS(stop_reason="end_turn", content=[NS(type="server_tool_use"), NS(type="text", text="The Seahawks won.")]))
    son = Assistant({}, client_factory=lambda: found)
    assert asyncio.run(son.search_web("who won?")) == "The Seahawks won."
    assert found.calls[0]["tools"][0]["type"] == "web_search_20250305"
    empty = Assistant({}, client_factory=lambda: Fake(NS(stop_reason="end_turn", content=[])))
    with pytest.raises(ToolError, match="nothing useful"):
        asyncio.run(empty.search_web("?"))


def test_the_voice_state_reaches_the_wall_and_bad_states_are_refused(camera, tmp_path):
    from tests.test_server import connect

    app = create_app((1280, 720), camera=camera, data_dir=tmp_path)
    with local_client(app) as c:
        from contextlib import ExitStack
        with ExitStack() as sockets:
            c.sockets = sockets
            ws, _ = connect(c, "projector")
            assert c.post("/api/assistant/state", json={"state": "speaking"}).status_code == 200
            msg = ws.receive_json()
            assert msg["type"] == "assistant" and msg["state"] == "speaking" and msg["voice"] is True
            assert c.post("/api/assistant/state", json={"state": "dancing"}).status_code == 400
