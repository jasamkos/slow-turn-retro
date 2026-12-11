"""Run: python3 -m unittest discover -s ~/.claude/hooks/slow-turn-retro -p 'test_*.py'"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slow_turn_retro as h

T0 = 1_800_000_000
LONG_ANSWER = " ".join(f"finding{i} explains module{i}" for i in range(40))


def iso(t):
    return datetime.fromtimestamp(T0 + t, timezone.utc).isoformat().replace("+00:00", "Z")


def prompt(t, text="do the thing", **extra):
    return {"type": "user", "uuid": f"u{t}", "sessionId": "s1", "timestamp": iso(t), "entrypoint": "cli",
            "origin": {"kind": "human"}, "message": {"role": "user", "content": text}, **extra}


def use(t, call_id, name, args, req):
    return {"type": "assistant", "timestamp": iso(t), "requestRef": req,
            "message": {"content": [{"type": "tool_use", "id": call_id, "name": name, "input": args}]}}


def result(t, call_id, **extra):
    return {"type": "user", "timestamp": iso(t), **extra,
            "message": {"content": [{"type": "tool_result", "tool_use_id": call_id, "content": "ok"}]}}


def say(t, text, req):
    return {"type": "assistant", "timestamp": iso(t), "requestRef": req,
            "message": {"content": [{"type": "text", "text": text}]}}


def bash(start, end, cmd, n):
    return [use(start, f"c{n}", "Bash", {"command": cmd}, f"r{n}"), result(end, f"c{n}")]


def slow_turn(answer="done"):
    return [prompt(0), *bash(5, 705, "npm test", 1), say(710, answer, "r2")]


def thinking_turn(extra=()):
    """70 model steps of 9 s with a 1 s tool call each: 700 s, no slow tool."""
    recs = [prompt(0)]
    for i in range(70):
        recs += bash(i * 10 + 9, i * 10 + 10, "true", i)
    return recs + list(extra)


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        h.STATE_DIR = os.path.join(self.dir.name, "state")

    def write(self, recs, name="t.jsonl"):
        path = os.path.join(self.dir.name, name)
        with open(path, "w") as f:
            f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in recs)
        return path

    def metrics(self, recs, end):
        return h.analyze(h.parse_claude(self.write(recs)), T0 + end)

    def stop(self, recs, at, tool="claude", **hook):
        path = recs if isinstance(recs, str) else self.write(recs)
        return h.run({"session_id": "s1", "transcript_path": path, **hook}, tool, T0 + at)

    def events(self):
        with open(os.path.join(h.STATE_DIR, "events.jsonl")) as f:
            return [json.loads(line) for line in f]


class ActiveTime(Base):
    def test_subtracts_user_wait_and_splits_tools_from_thinking(self):
        recs = [prompt(0), *bash(10, 700, "npm test", 1),
                use(700, "q", "AskUserQuestion", {}, "r2"), result(800, "q"), say(900, "done", "r3")]
        m = self.metrics(recs, 900)
        self.assertEqual((m["wall_s"], m["user_wait_s"], m["active_s"]), (900, 100, 800))
        self.assertEqual((m["tools_s"], m["thinking_s"], m["max_tool_s"], m["tool_calls"]), (690, 110, 690, 2))
        self.assertEqual(m["slow_tools"], [[690.0, "Bash", "npm test"]] if False else [(690.0, "Bash", "npm test")])

    def test_turn_starts_at_latest_real_prompt_ignoring_injected_noise(self):
        noise = [{"type": "user", "isMeta": True, "timestamp": iso(650), "message": {"content": "Stop hook feedback:\nx"}},
                 prompt(660, f"{h.SENTINEL} Slow turn"),
                 {"type": "user", "timestamp": iso(670), "origin": {"kind": "task-notification"},
                  "message": {"content": "<task-notification>"}}]
        m = self.metrics([prompt(0, "old"), say(5, "ok", "r0"), prompt(100), *bash(110, 640, "make", 1), *noise], 700)
        self.assertEqual(m["wall_s"], 600)

    def test_gap_before_notification_wake_is_idle_wait(self):
        wake = {"type": "user", "timestamp": iso(500), "origin": {"kind": "task-notification"},
                "message": {"content": "<task-notification>"}}
        m = self.metrics([prompt(0), say(100, "started background job", "r1"), wake, say(520, "done", "r2")], 520)
        self.assertEqual((m["idle_wait_s"], m["active_s"]), (400, 120))

    def test_slash_command_starts_turn(self):
        command = {"type": "user", "uuid": "u2", "sessionId": "s1", "timestamp": iso(5000),
                   "message": {"content": "<command-name>/code-review</command-name>"}}
        turn = h.parse_claude(self.write([prompt(0), say(5, "ok", "r0"), command, *bash(5010, 5100, "make", 1)]))
        self.assertEqual((turn["key"], turn["start"]), ("s1:u2", T0 + 5000))

    def test_gap_before_idle_compaction_is_not_active_and_does_not_move_end(self):
        summary = {"type": "user", "timestamp": iso(4000), "message": {"content": "This session is being continued"}}
        turn = h.parse_claude(self.write([prompt(0), say(100, "done", "r1"), summary]))
        self.assertEqual((turn["end"], h.analyze(turn, T0 + 4000)["active_s"]), (T0 + 100, 100))

    def test_poll_with_no_events_is_idle_wait_and_poll_with_events_is_tool_time(self):
        recs = [prompt(0), use(10, "p1", "Poll", {}, "r1"), result(410, "p1"),
                use(420, "p2", "Poll", {}, "r2"), result(720, "p2")]
        recs[2]["message"]["content"][0]["content"] = "(no pending events)"
        m = self.metrics(recs, 720)
        self.assertEqual((m["idle_wait_s"], m["max_tool_s"], m["active_s"]), (400, 300, 320))

    def test_harness_issued_zero_latency_steps_are_dropped(self):
        self.assertEqual(h.step_latencies([(0, False, None), (0, True, None), (0, False, None), (7, True, "r1")]), [7])

    def test_user_approved_call_is_user_wait(self):
        recs = [prompt(0), use(10, "c1", "Bash", {"command": "terraform apply"}, "r1"),
                result(310, "c1", permissionDecision={"decision": "accept", "source": "user_temporary"})]
        self.assertEqual(self.metrics(recs, 310)["user_wait_s"], 300)

    def test_overlapping_watches_are_merged_before_subtracting(self):
        recs = [prompt(0), use(100, "a", "Bash", {"command": "gh run watch 1"}, "r1"),
                use(200, "b", "Bash", {"command": "gh pr checks 7 --watch"}, "r1"), result(400, "a"), result(500, "b")]
        m = self.metrics(recs, 600)
        self.assertEqual((m["watch_wait_s"], m["active_s"], m["max_tool_s"]), (400, 200, 0))

    def test_local_file_tools_are_excluded_from_tool_time(self):
        recs = [prompt(0), use(10, "e", "Edit", {"file_path": "a"}, "r1"), use(10, "w", "Write", {"file_path": "b"}, "r1"),
                result(410, "e"), result(410, "w")]
        m = self.metrics(recs, 420)
        self.assertEqual((m["max_tool_s"], m["slow_tools"], m["tools_s"], m["tool_calls"]), (0.0, [], 0, 2))

    def test_median_step_latency_groups_blocks_of_one_request(self):
        recs = [prompt(0), say(20, "thinking aloud", "r1"), *bash(40, 50, "ls", 1), say(110, "done", "r2")]
        recs[2]["requestRef"] = "r1"
        self.assertEqual(h.step_latencies(h.parse_claude(self.write(recs))["events"]), [40, 60])


class ShellClassification(unittest.TestCase):
    def kind(self, cmd, dur=100.0):
        return h.classify_shell(cmd, dur)

    def test_watchers_match_at_command_position_in_raw_command(self):
        padding = "echo " + "x" * 400
        for cmd in ("gh run watch 123", "cd repo && gh pr checks 5 --watch", "timeout 600 kubectl logs -f pod",
                    "FOO=1 tail -n 5 -f build.log", "aws logs tail grp --follow | grep ERR", f"{padding}; gh run watch"):
            self.assertEqual(self.kind(cmd), ("watch", 100.0), cmd)

    def test_quoted_text_and_heredocs_are_not_watchers(self):
        for cmd in ('echo "gh run watch 1"', "git commit -m 'kubectl logs -f pod'", "docker rm -f old",
                    "cat <<'EOF' > notes.md\ntail -f app.log\ngh run watch\nEOF\nls", "grep -rf pats src"):
            self.assertEqual(self.kind(cmd), ("tool", 0.0), cmd)

    def test_sleep_is_timer_wait(self):
        self.assertEqual(self.kind("sleep 30 && gh run view 1"), ("timer", 30.0))
        self.assertEqual(self.kind("sleep 2m; echo x", 500.0), ("timer", 120.0))
        self.assertEqual(self.kind("until gh run view 1 | grep -q completed; do sleep 20; done"), ("timer", 100.0))
        self.assertEqual(self.kind("echo 'sleep 30'"), ("tool", 0.0))


class Gates(Base):
    def reasons(self):
        return [(e["decision"], e.get("reason")) for e in self.events()]

    def test_fires_on_slow_interactive_turn_with_timing_breakdown(self):
        out = self.stop(slow_turn(), 710)
        self.assertEqual(out["decision"], "block")
        self.assertIn("11m50s active = 11m40s tool calls + 0m10s model thinking", out["reason"])
        self.assertIn("Bash 11m40s `npm test`", out["reason"])
        self.assertTrue(out["reason"].startswith(h.SENTINEL))
        self.assertEqual(self.reasons(), [("fire", None)])

    def test_gate_1_active_under_600s(self):
        self.assertIsNone(self.stop([prompt(0), *bash(5, 500, "npm test", 1)], 590))
        watch = [prompt(0), *bash(5, 400, "gh run watch 1", 1), *bash(400, 700, "npm test", 2)]
        self.assertIsNone(self.stop(watch, 700))
        self.assertEqual(self.reasons(), [("skip", "active_under_600s")] * 2)

    def test_gate_2_non_interactive(self):
        self.assertIsNone(self.stop([prompt(0, entrypoint="sdk-cli"), *slow_turn()[1:]], 710))
        self.assertIsNone(self.stop(slow_turn(), 710, agent_id="a1"))
        self.assertIsNone(self.stop([say(5, "no human prompt", "r1")], 710))
        self.assertEqual(self.reasons(), [("skip", "non_interactive")] * 3)

    def test_gate_3_thinking_only_even_with_user_answer(self):
        question = [use(700, "q", "AskUserQuestion", {}, "rq"), result(900, "q")]
        self.assertIsNone(self.stop(thinking_turn(question), 900))
        self.assertEqual(self.reasons(), [("skip", "thinking_only")])

    def test_gate_3_keeps_timer_polled_turns(self):
        out = self.stop(thinking_turn(bash(700, 790, "sleep 90; nevia status job1", 99)), 790)
        self.assertEqual(out["decision"], "block")
        self.assertEqual(self.events()[0]["timer_wait_s"], 90)

    def test_gate_4_provider_latency(self):
        recs = [prompt(0)]
        for i in range(8):
            recs += bash(i * 100 + 60, i * 100 + 100, "make build", i)
        self.assertIsNone(self.stop(recs, 800))
        self.assertEqual(self.reasons(), [("skip", "provider_latency")])
        self.assertEqual(self.events()[0]["median_step_latency_s"], 60)


class OncePerTurn(Base):
    def test_fires_once_then_logs_completion_with_retro_s(self):
        recs = slow_turn()
        self.assertEqual(self.stop(recs, 710)["decision"], "block")
        self.assertIsNone(self.stop(recs + [say(800, "done\n\nSpeedup retro: nothing", "r3")], 830))
        self.assertIsNone(self.stop(recs, 900))
        done = self.events()[1:]
        self.assertEqual([(e["decision"], e["retro_s"], e.get("late")) for e in done],
                         [("complete", 120, None), ("complete", 190, True)])
        self.assertNotIn("rescued", done[0])

    def test_seen_guard_runs_before_thinking_and_latency_gates(self):
        self.assertEqual(self.stop(slow_turn(), 710)["decision"], "block")
        h.MIN_TOOL_S, old = 10_000, h.MIN_TOOL_S
        self.addCleanup(setattr, h, "MIN_TOOL_S", old)
        self.assertIsNone(self.stop(slow_turn(), 800))
        self.assertEqual(self.events()[-1]["decision"], "complete")

    def test_seen_turns_are_capped_fifo(self):
        seen = {f"k{i}": {} for i in range(h.SEEN_CAP + 5)}
        os.makedirs(h.STATE_DIR)
        h.save_seen(seen)
        self.assertEqual(list(h.load_seen())[:1] + [len(h.load_seen())], ["k5", h.SEEN_CAP])


class AnswerRescue(Base):
    def test_blocks_once_when_final_message_dropped_the_answer(self):
        feedback = {"type": "user", "isMeta": True, "timestamp": iso(711),
                    "message": {"content": f"Stop hook feedback:\n{h.SENTINEL} Slow turn"}}
        recs = slow_turn(LONG_ANSWER)
        self.stop(recs, 710)
        recs.append(feedback)
        out = self.stop(recs + [say(800, "Speedup retro: cached the build.", "r3")], 800)
        self.assertEqual(out["decision"], "block")
        self.assertIn(LONG_ANSWER, out["reason"])
        self.assertIsNone(self.stop(recs + [say(850, "Speedup retro: cached the build.", "r4")], 850))
        self.assertEqual([(e["decision"], e.get("rescued"), e.get("retro_s")) for e in self.events()[1:]],
                         [("rescue", None, None), ("complete", True, 140)])

    def test_no_rescue_when_answer_leads_final_message(self):
        recs = slow_turn(LONG_ANSWER)
        self.stop(recs, 710)
        final = LONG_ANSWER + "\n\nSpeedup retro: cached the build."
        self.assertIsNone(self.stop(recs, 800, last_assistant_message=final))
        self.assertEqual(self.events()[-1]["decision"], "complete")


def codex_turn(source="cli"):
    line = lambda t, kind, payload: {"timestamp": iso(t), "type": kind, "payload": payload}
    args = json.dumps({"cmd": "cargo test"})
    return [
        line(0, "session_meta", {"source": source, "originator": "codex_cli_rs"}),
        line(0, "event_msg", {"type": "item_completed", "item": {"type": "UserMessage", "id": "m1", "content": [{"type": "text", "text": "fix it"}]}}),
        line(4, "response_item", {"type": "reasoning"}),
        line(5, "response_item", {"type": "function_call", "name": "exec_command", "call_id": "c1", "arguments": args}),
        line(705, "response_item", {"type": "function_call_output", "call_id": "c1", "output": "ok"}),
        line(706, "response_item", {"type": "custom_tool_call", "name": "apply_patch", "call_id": "c2", "input": "*** Begin Patch"}),
        line(906, "response_item", {"type": "custom_tool_call_output", "call_id": "c2", "output": "ok"}),
        line(910, "response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "fixed"}]}),
    ]


class Codex(Base):
    def test_interactive_codex_turn_fires_and_excludes_apply_patch(self):
        path = self.write(codex_turn(), "rollout.jsonl")
        m = h.analyze(h.parse_codex(path), T0 + 910)
        self.assertEqual((m["active_s"], m["max_tool_s"], m["tool_calls"], m["median_step_latency_s"]), (910, 700, 2, 4))
        self.assertEqual(self.stop(path, 910, tool="codex")["decision"], "block")

    def test_codex_exec_run_is_non_interactive(self):
        self.assertIsNone(self.stop(self.write(codex_turn("exec"), "rollout.jsonl"), 910, tool="codex"))
        self.assertEqual(self.events()[0]["reason"], "non_interactive")


class Cli(Base):
    def test_hook_fails_open_on_bad_input(self):
        stdin, sys.stdin = sys.stdin, io.StringIO(json.dumps({"transcript_path": "/nonexistent.jsonl"}))
        self.addCleanup(setattr, sys, "stdin", stdin)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(h.main(["--tool", "claude"]), 0)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.events()[0]["decision"], "error")

    def test_dry_run_prints_metrics_and_decision(self):
        out = io.StringIO()
        with redirect_stdout(out):
            h.main(["--dry-run", self.write(slow_turn())])
        got = json.loads(out.getvalue())
        for key in ("active_s", "user_wait_s", "timer_wait_s", "max_tool_s", "tool_calls", "median_step_latency_s"):
            self.assertIn(key, got)
        self.assertEqual(got["decision"], "fire")


if __name__ == "__main__":
    unittest.main()
