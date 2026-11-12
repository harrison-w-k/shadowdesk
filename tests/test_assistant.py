"""Son, the voice assistant, with a fake Claude: no network, no API key."""

import asyncio
from datetime import datetime
from types import SimpleNamespace as NS

import pytest

from shadowdesk.assistant import FORGET_AFTER, MAX_ROUNDS, Assistant, AssistantError, Tool, ToolError
from shadowdesk.server import create_app
from tests.test_server import local_client


def text(t):
    return NS(type="text", text=t)


def use(name, args, id="t1"):
    return NS(type="tool_use", name=name, input=args, id=id)


def reply(*content, stop=None):
    stop = stop or ("tool_use" if any(c.type == "tool_use" for c in content) else "end_turn")
    return NS(content=list(content), stop_reason=stop)


class FakeClaude:
    """Answers with the scripted responses in order and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = NS(create=self.create)

    async def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make(claude, tools=None, clock=lambda: 0.0):
    return Assistant(tools or {}, client_factory=lambda: claude, clock=clock,
                     now=lambda: datetime(2026, 11, 6, 13, 5))


def run(coro):
    return asyncio.run(coro)


def test_a_plain_question_gets_a_spoken_reply_with_the_time_attached():
    claude = FakeClaude(reply(text("It's five past one.")))
    out = run(make(claude).ask("  what   time is it "))
    assert out == {"heard": "what time is it", "reply": "It's five past one.", "did": []}
    req = claude.requests[0]
    assert req["model"] == "claude-haiku-5-5"
    assert req["output_config"] == {"effort": "low"}
    assert req["messages"][0]["content"] == "[Friday 06 November 2026, 13:05] what time is it"


def test_tools_run_and_their_results_go_back_together():
    calls = []

    async def press(args):
        calls.append(args)
        return f"pressed {args['key']}"

    tools = {"press": Tool("Press a key", {"key": {"type": "string"}}, press),
             "weather": Tool("Weather", {}, lambda _: asyncio.sleep(0, result={"temp": 12}))}
    claude = FakeClaude(
        reply(use("press", {"key": "next"}, "a"), use("weather", {}, "b")),
        reply(text("Skipped, and it's 12 degrees.")),
    )
    out = run(make(claude, tools).ask("skip this and what's the weather"))
    assert calls == [{"key": "next"}]
    assert out["did"] == [{"tool": "press", "input": {"key": "next"}, "ok": True},
                          {"tool": "weather", "input": {}, "ok": True}]
    results = claude.requests[1]["messages"][-1]
    assert results["role"] == "user"
    assert [r["tool_use_id"] for r in results["content"]] == ["a", "b"]
    assert results["content"][1]["content"] == '{"temp": 12}'
    # tool definitions are strict, sorted, and closed to extra fields
    names = [t["name"] for t in claude.requests[0]["tools"]]
    assert names == ["press", "weather"]
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in claude.requests[0]["tools"])


def test_a_failing_or_unknown_tool_is_reported_to_claude_not_raised():
    async def broken(_):
        raise ToolError("no place is set")

    claude = FakeClaude(
        reply(use("weather", {}, "a"), use("launch_rockets", {}, "b")),
        reply(text("I don't know where you are.")),
    )
    out = run(make(claude, {"weather": Tool("w", {}, broken)}).ask("weather?"))
    errors = claude.requests[1]["messages"][-1]["content"]
    assert errors[0] == {"type": "tool_result", "tool_use_id": "a", "content": "no place is set", "is_error": True}
    assert errors[1]["is_error"] and "no tool called" in errors[1]["content"]
    assert [d["ok"] for d in out["did"]] == [False, False]


def test_follow_ups_share_a_conversation_until_it_goes_quiet():
    now = [0.0]
    claude = FakeClaude(reply(text("12 degrees.")), reply(text("Rain tomorrow.")), reply(text("Hello.")))
    son = make(claude, clock=lambda: now[0])
    run(son.ask("weather?"))
    run(son.ask("and tomorrow?"))
    assert len(claude.requests[1]["messages"]) == 3  # question, answer, follow-up
    now[0] += FORGET_AFTER + 1
    run(son.ask("hi"))
    assert len(claude.requests[2]["messages"]) == 1  # a fresh start


def test_empty_or_huge_speech_is_refused_before_calling_claude():
    claude = FakeClaude()
    with pytest.raises(ToolError):
        run(make(claude).ask("   "))
    with pytest.raises(ToolError):
        run(make(claude).ask("x" * 5000))
    assert claude.requests == []


def test_a_refusal_is_said_kindly_and_forgotten():
    claude = FakeClaude(reply(stop="refusal"), reply(text("Hi.")))
    son = make(claude)
    assert "can't help" in run(son.ask("something bad"))["reply"]
    run(son.ask("hello"))
    assert len(claude.requests[1]["messages"]) == 1


def test_a_tool_loop_is_cut_off():
    claude = FakeClaude(*[reply(use("w", {})) for _ in range(MAX_ROUNDS)])
    out = run(make(claude, {"w": Tool("w", {}, lambda _: asyncio.sleep(0, result="ok"))}).ask("loop"))
    assert "too many steps" in out["reply"]


def test_api_failures_become_a_clear_error_and_the_turn_is_dropped():
    import anthropic

    claude = FakeClaude(anthropic.APIConnectionError(request=None), reply(text("Back.")))
    son = make(claude)
    with pytest.raises(AssistantError, match="can't reach Claude"):
        run(son.ask("hello"))
    run(son.ask("hello again"))
    assert len(claude.requests[1]["messages"]) == 1


def test_the_endpoint_answers_and_tells_every_page(camera, tmp_path):
    claude = FakeClaude(reply(use("press_media_key", {"key": "next"})), reply(text("Skipped.")))
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True, assistant_client=lambda: claude)
    with local_client(app) as c:
        r = c.post("/api/assistant", json={"text": "next song"})
        assert r.status_code == 200
        assert r.json()["reply"] == "Skipped."
        assert r.json()["did"] == [{"tool": "press_media_key", "input": {"key": "next"}, "ok": True}]
        result = claude.requests[1]["messages"][-1]["content"][0]["content"]
        assert result == "dry run: media key next"  # dry run is honoured
        assert c.post("/api/assistant", json={"text": ""}).status_code == 400


def test_the_endpoint_says_when_claude_is_unreachable(camera, tmp_path):
    def no_key():
        raise RuntimeError("Could not resolve authentication method")

    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, assistant_client=no_key)
    with local_client(app) as c:
        r = c.post("/api/assistant", json={"text": "hi"})
        assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_tools_that_need_setup_say_so(camera, tmp_path):
    claude = FakeClaude(reply(use("get_weather", {}), use("switch_scene", {"name": "nope"}, "t2")), reply(text("ok")))
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, assistant_client=lambda: claude)
    with local_client(app) as c:
        c.post("/api/assistant", json={"text": "weather, then the nope scene"})
    weather, scene = claude.requests[1]["messages"][-1]["content"]
    assert weather["is_error"] and "Elements page" in weather["content"]
    assert scene["is_error"] and "the scenes are: default" in scene["content"]
