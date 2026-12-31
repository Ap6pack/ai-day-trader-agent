"""The copilot through the real SDK, against a local stand-in for the Claude API."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

anthropic = pytest.importorskip("anthropic")

from trader import copilot, halt, tools  # noqa: E402
from trader.copilot import Copilot, Memory  # noqa: E402

USAGE = {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def text(value):
    return {"type": "text", "text": value}


def thinking(value=""):
    return {"type": "thinking", "thinking": value, "signature": "sig"}


def use(name, args, id="toolu_1", raw=None):
    return {"type": "tool_use", "id": id, "name": name, "input": args, "raw": raw}


def sse(blocks, stop, model):
    def line(kind, **data):
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"
    out = [line("message_start", message={"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": [],
                                          "stop_reason": None, "stop_sequence": None, "usage": {**USAGE, "output_tokens": 1}})]
    for i, b in enumerate(blocks):
        start, deltas = dict(b), []
        if b["type"] == "text":
            start["text"], deltas = "", [{"type": "text_delta", "text": part} for part in (b["text"][:3], b["text"][3:])]
        elif b["type"] == "thinking":
            start.update(thinking="", signature="")
            deltas = ([{"type": "thinking_delta", "thinking": b["thinking"]}] if b["thinking"] else []) + [
                {"type": "signature_delta", "signature": b["signature"]}]
        elif b["type"] == "tool_use":
            raw = start.pop("raw") or json.dumps(b["input"])
            start["input"], deltas = {}, [{"type": "input_json_delta", "partial_json": raw}]
        out.append(line("content_block_start", index=i, content_block=start))
        out += [line("content_block_delta", index=i, delta=d) for d in deltas]
        out.append(line("content_block_stop", index=i))
    out.append(line("message_delta", delta={"stop_reason": stop, "stop_sequence": None}, usage=USAGE))
    out.append(line("message_stop"))
    return "".join(out).encode()


class Api:
    """Answers each request with the next scripted reply, and keeps the requests."""

    def __init__(self):
        self.requests, self.headers, self.replies = [], [], []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                api.requests.append(body)
                api.headers.append(dict(self.headers))
                reply = api.replies.pop(0)
                if isinstance(reply, int):
                    data, status, kind = json.dumps({"type": "error", "error": {"type": "e", "message": "no"}}).encode(), reply, "application/json"
                else:
                    data, status, kind = sse(*reply), 200, "text/event-stream"
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def say(self, *blocks, stop="end_turn", model="claude-opus-5-6"):
        self.replies.append((list(blocks), stop, model))


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    for name in ("COPILOT_MODEL", "COPILOT_EFFORT", "COPILOT_MAX_USD_PER_DAY"):
        monkeypatch.delenv(name, raising=False)
    server = Api()
    yield server
    server.server.shutdown()


@pytest.fixture
def bot(api):
    return Copilot(tools.Desk.open(), anthropic.Anthropic(api_key="test", base_url=api.url, max_retries=0))


def test_it_uses_tools_and_only_ever_appends(api, bot):
    events = []
    api.say(thinking(), thinking("Checking the price first."), use("get_quotes", {"symbols": ["NVDA"]}, "a"),
            use("get_quotes", {"symbols": "NVDA"}, "b"), stop="tool_use")
    api.say(text("NVDA trades here."))
    assert bot.ask("How is NVDA?", events.append, {"symbol": "NVDA"}) == "NVDA trades here."
    api.say(text("Yes."))
    bot.ask("Sure?")

    first, second, third = api.requests
    for request in api.requests:
        assert request["model"] == "claude-opus-5-6" and request["output_config"] == {"effort": "medium"}
        assert request["thinking"] == {"type": "adaptive", "display": "updates"} and request["fallbacks"] == "default"
        assert not {"temperature", "top_p", "tool_choice"} & set(request)
        assert request["system"] == first["system"] and request["tools"] == first["tools"]
    assert "server-side-fallback" in api.headers[0]["anthropic-beta"] and "display-updates" in api.headers[0]["anthropic-beta"]
    assert second["messages"][:1] == first["messages"] and third["messages"][:3] == second["messages"], "history must only grow"
    assert [b["type"] for b in second["messages"][1]["content"]] == ["thinking", "thinking", "tool_use", "tool_use"]
    good, bad = second["messages"][2]["content"]
    assert (good["tool_use_id"], good["is_error"]) == ("a", False) and '"last"' in good["content"]
    assert bad["is_error"] and "Invalid input" in bad["content"]
    assert "Chart open on: NVDA" in first["messages"][0]["content"][0]["text"] and "DEMO MODE" in first["messages"][0]["content"][0]["text"]
    assert [e["type"] for e in events][:3] == ["start", "note", "tool"] and events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "text") == "NVDA trades here."


def test_a_proposal_waits_for_a_person_and_is_filed_for_scoring(api, bot):
    api.say(use("propose_order", {"ticket": {"symbol": "nvda", "side": "buy", "qty": 1}, "thesis": "gap held above VWAP",
                                  "confidence": 0.55, "destination": "default"}), stop="tool_use")
    api.say(text("Filed."))
    bot.ask("Any trade?")
    [proposal] = bot.desk.proposals.list()
    assert proposal["status"] == "pending" and proposal["author"] == "copilot"
    assert bot.desk.portfolios.held("default", "NVDA") == 0
    [decision] = bot.desk.journal.decisions(5)
    assert (decision["mode"], decision["confidence"]) == ("copilot", 0.55)


def test_no_tool_can_trade_or_loosen_anything():
    assert {t.name for t in tools.TOOLS.values() if t.acts} == {"propose_order", "propose_options", "create_alert", "halt_trading"}
    for spec in tools.TOOLS.values():
        assert spec.schema["additionalProperties"] is False and len(spec.description) > 40


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "schema_enforcement_failed", "model_context_window_exceeded"])
def test_tools_do_not_run_when_the_answer_was_cut_off(api, bot, stop):
    api.say(use("halt_trading", {"reason": "cut off here"}), stop=stop)
    bot.ask("Go")
    assert bot.transcript[-1]["error"] and not halt.is_halted()
    api.say(text("Fine."))
    assert bot.ask("Again") == "Fine.", "the conversation must stay usable"
    assert [m["role"] for m in api.requests[-1]["messages"]] == ["user", "user"]


def test_after_another_model_took_over_its_predecessors_calls_are_dropped(api, bot):
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-6"}, "to": {"model": "claude-opus-4-8"}}
    api.say(thinking(), use("halt_trading", {"reason": "from the first model"}, "old"), fallback,
            use("get_quotes", {"symbols": ["F"]}, "new"), stop="tool_use", model="claude-opus-4-8")
    api.say(text("Done."))
    bot.ask("Go")
    assert not halt.is_halted()
    sent = api.requests[1]["messages"]
    assert [b["type"] for b in sent[1]["content"]] == ["fallback", "tool_use"] and len(sent[2]["content"]) == 1


def test_unreadable_tool_input_is_asked_for_again(api, bot):
    api.say(text("Let me look. "), use("get_quotes", {}, raw='{"symbols": ]['), stop="tool_use")
    api.say(text("Sorry, done."))
    assert bot.ask("Go") == "Sorry, done."
    assert api.requests[0]["messages"] == api.requests[1]["messages"]


@pytest.mark.parametrize("status, says", [(400, "press NEW"), (401, "ant auth login"), (403, "may not use"), (404, "does not know the model"),
                                          (429, "rate limit"), (500, "API error 500")])
def test_api_errors_are_explained(api, bot, status, says):
    api.replies.append(status)
    bot.ask("Go")
    assert says in bot.transcript[-1]["error"]


def test_the_daily_limit_stops_it(api, bot, monkeypatch):
    monkeypatch.setenv("COPILOT_MAX_USD_PER_DAY", "0.0014")
    api.say(text("One."))
    assert bot.ask("Go") == "One."
    assert bot.spent == pytest.approx((100 * 4 + 50 * 20) / 1e6) == bot.spent_today()
    assert "limit" in bot.ask("More") and len(api.requests) == 1


def test_an_answer_stopped_halfway_still_counts_towards_the_daily_limit(api, bot):
    api.say(text("One. " * 60))
    bot.ask("Go", lambda e: bot.stop() if e["type"] == "text" and len(e["text"]) > 100 else None)
    assert bot.transcript[-1]["error"] == "Stopped"
    assert bot.spent_today() == bot.spent >= 100 * 4 / 1e6, "the question itself is billed in full"
    assert bot.spent > 100 * 4 / 1e6 + 90 * 20 / 1e6, "and so is what had been written"


def test_stop_between_tools_keeps_every_call_answered(api, bot):
    api.say(use("get_quotes", {"symbols": ["F"]}, "a"), use("get_quotes", {"symbols": ["F"]}, "b"), stop="tool_use")
    bot.ask("Go", lambda e: bot.stop() if e["type"] == "tool" else None)
    assert bot.transcript[-1]["error"] == "Stopped"
    calls, results = bot.messages[-2:]
    assert [r["tool_use_id"] for r in results["content"]] == [c.id for c in calls["content"]]
    assert all("stopped" in r["content"] for r in results["content"])


def test_one_question_at_a_time(api, bot):
    seen = []

    def second(event):
        if event["type"] == "start":
            for attempt in (lambda: bot.ask("Me too"), bot.reset):
                with pytest.raises(copilot.Busy):
                    attempt()
                seen.append(1)
    api.say(text("One."))
    bot.ask("Go", second)
    assert len(seen) == 2 and bot.busy is False
    bot.reset()
    assert bot.messages == [] and bot.transcript == []


@pytest.fixture
def restart(api):
    """A copilot as a desk that starts now would have it: only what was saved is left."""
    def start():
        desk = tools.Desk.open()
        return Copilot(desk, anthropic.Anthropic(api_key="test", base_url=api.url, max_retries=0), Memory(desk.journal.path))
    return start


def test_after_a_restart_claude_gets_the_same_conversation_byte_for_byte(api, restart):
    """Its reasoning is signed for the exact conversation before it: one changed byte and the API refuses it."""
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-6"}, "to": {"model": "claude-opus-4-8"},
                "trigger": {"type": "refusal", "category": None}}
    first = restart()
    api.say(thinking(), thinking("Checking é ✓"), use("get_quotes", {"symbols": ["NVDA"]}, "a"), stop="tool_use")
    api.say(thinking(), fallback, text("It is up 1.50%…"), model="claude-opus-4-8")
    first.ask("How is NVDA?")

    second = restart()
    assert (second.transcript, second.spent) == (first.transcript, first.spent) and second.spent > 0
    for bot in (first, second):
        api.say(text("Yes."))
        bot.ask("Sure?")
    never_stopped, restarted = api.requests[-2:]
    assert len(restarted["messages"]) == 5
    assert json.dumps(restarted["messages"][:-1]) == json.dumps(never_stopped["messages"][:-1])
    assert (restarted["system"], restarted["tools"]) == (never_stopped["system"], never_stopped["tools"])


def test_when_the_instructions_changed_only_the_reasoning_is_left_out(api, restart, monkeypatch):
    api.say(thinking(), use("get_quotes", {"symbols": ["NVDA"]}, "a"), stop="tool_use")
    api.say(thinking())     # an answer with nothing in it but reasoning
    restart().ask("How is NVDA?")
    monkeypatch.setattr(copilot, "SYSTEM", copilot.SYSTEM + "One more rule.\n")
    api.say(text("Yes."))
    assert restart().ask("Sure?") == "Yes."
    assert [[b["type"] for b in m["content"]] for m in api.requests[-1]["messages"]] == [
        ["text", "text"], ["tool_use"], ["tool_result"], ["text", "text"]]


def test_a_restart_in_the_middle_of_an_answer_says_so(api, restart):
    def killed(event):
        if event["type"] == "tool":
            raise KeyboardInterrupt

    api.say(use("get_quotes", {"symbols": ["NVDA"]}), stop="tool_use")
    with pytest.raises(KeyboardInterrupt):
        restart().ask("How is NVDA?", killed)
    bot = restart()
    assert [m["role"] for m in bot.transcript] == ["user", "assistant"] and "desk stopped" in bot.transcript[-1]["error"]
    api.say(text("Up."))
    assert bot.ask("And now?") == "Up."
    assert "error" not in restart().transcript[-1]


def test_new_erases_the_saved_conversation(api, restart):
    api.say(text("One."))
    bot = restart()
    bot.ask("Go")
    bot.reset()
    after = restart()
    assert (after.messages, after.transcript, after.spent) == ([], [], 0.0)


def test_a_broken_memory_costs_the_memory_and_not_the_answer(api, restart, monkeypatch):
    bot = restart()
    bot.memory.save({"messages": "nonsense"})
    assert restart().transcript == []

    def full(state):
        raise OSError("disk full")
    monkeypatch.setattr(bot.memory, "save", full)
    api.say(text("One."))
    assert bot.ask("Go") == "One."


def test_a_question_from_the_terminal_leaves_the_desks_conversation_alone(api, bot, restart):
    api.say(text("In the desk."))
    restart().ask("Go")
    api.say(text("In the terminal."))
    bot.ask("Go")
    assert len(api.requests[-1]["messages"]) == 1 and restart().transcript[-1]["text"] == "In the desk."
