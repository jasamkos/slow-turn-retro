#!/usr/bin/env python3
"""slow-turn-retro: Stop hook for Claude Code and Codex.

After an interactive turn with 10+ minutes of active time, block the Stop once
and ask the agent for a short speedup retro. Fail-open: any error exits 0.

  hook:    slow_turn_retro.py --tool claude|codex     (hook JSON on stdin)
  inspect: slow_turn_retro.py --dry-run TRANSCRIPT [--tool claude|codex]
"""
import fcntl
import json
import os
import re
import sys
import time
from datetime import datetime

MIN_ACTIVE_S = 600  # gate 1
MIN_TOOL_S = 30  # gate 3: slowest non-file tool call
MIN_TIMER_S = 60  # gate 3: timer/sleep wait
MAX_MEDIAN_STEP_S = 45  # gate 4: provider latency
SLOW_TOOL_S = 15
MIN_STEP_S = 0.5  # shorter "steps" are tool calls the harness issued itself, not model latency
SEEN_CAP = 400
SENTINEL = "[slow-turn-retro]"
STATE_DIR = os.environ.get("SLOW_TURN_RETRO_STATE") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "state"
)

FILE_TOOLS = {"read", "edit", "write", "multiedit", "notebookedit", "apply_patch"}
USER_TOOLS = {"askuserquestion", "exitplanmode", "request_user_input"}
IDLE_TOOLS = {"taskoutput", "wait_agent", "wait"}
SHELL_TOOLS = {"bash", "exec_command", "shell", "local_shell"}

HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?^\s*\2\s*$", re.S | re.M)
QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
SPLIT = re.compile(r"\|\||&&|[;|&\n]|\$\(|`")
PREFIX = re.compile(r"^(?:\s*(?:do|then|else|time|sudo|nohup|command|exec|[!{(]|\w+=\S*|timeout\s+\S+)\s+)*")
LOOP = re.compile(r"^(?:while|until|for)\b")
SLEEP = re.compile(r"^sleep\b(?:\s+([\d.]+)([smhd]?))?")
UNIT = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
WATCH = [re.compile("^" + p) for p in (
    r"gh\s+run\s+watch\b",
    r"(?:gh|glab)\b.*\s--watch\b",
    r"kubectl\s+(?:rollout\s+status|wait)\b",
    r"kubectl\s+get\b.*\s(?:-w|--watch)\b",
    r"argocd\s+app\s+wait\b",
    r"(?:tail|journalctl)\b.*\s(?:-[a-zA-Z0-9]*[fF]\b|--follow\b)",
    r"(?:kubectl|docker|podman|docker-compose)\s+(?:compose\s+)?logs\b.*\s(?:-[a-z]*f\b|--follow\b)",
    r"stern\b",
    r"\S+\b.*\s--follow\b",
)]
WORD = re.compile(r"\w{3,}")

RETRO = """{sentinel} Slow turn: {timing}

Slowness is a bug. Before finishing, run a short speedup retro on this turn:

1. Fix the default path. Ship safe, reversible speedups directly where the work runs by default: code, CLI default, config, cache, parallel runner, narrower test target, shared helper, or a fast PreToolUse guard for a recurring slow or hanging shell pattern (interactive prompt missing -y, unfiltered recursive grep -r over data/cache/venv directories). No opt-in flags nobody passes, no doc-only notes for slowness that can be fixed.
2. Only optimize what will run again: shared tooling and active multi-run pipelines. Skip one-off scripts, finished migrations, superseded experiments and irreducible external waits. Never cut accuracy, verification or scope the user cares about. Ask before anything costly, outward-facing or risky.
3. Timebox: about 2-3 minutes for a local speedup (longer only for shared cross-project tooling). If a change hits an unexpected hang, failure or cascading breakage and is not green within about 3 minutes, revert it and finish.
4. Verify the speedup, record reusable findings in the project's durable notes, and finish concisely. If nothing meaningful can safely be sped up, say so in one sentence.

Final message format: the reply you gave before this retro may be collapsed by the UI. Lead your final message with your complete answer to the user's request, then append a brief `Speedup retro:` note at the bottom."""

RESCUE = """{sentinel} Your final message dropped the answer you gave before the speedup retro, and the UI may have collapsed that earlier reply. Send one more final message: the complete answer first (below, updated if the retro changed anything), then the brief `Speedup retro:` note at the bottom. Do no further work.

Answer before the retro:
{pre}"""


def ts(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return None


def merge(spans):
    out = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(spans):
    return sum(b - a for a, b in merge(spans))


def classify_shell(cmd, dur):
    """Return (kind, passive seconds) for a raw shell command that ran for dur seconds."""
    bare = QUOTED.sub('""', HEREDOC.sub("", cmd))
    segs = [PREFIX.sub("", s).strip() for s in SPLIT.split(bare)]
    if any(w.match(s) for s in segs for w in WATCH):
        return "watch", dur
    naps = [m for m in map(SLEEP.match, segs) if m]
    if not naps:
        return "tool", 0.0
    if any(LOOP.match(s) for s in segs) or not all(m[1] for m in naps):
        return "timer", dur  # polling loop or sleep $VAR: the whole call is waiting
    return "timer", min(sum(float(m[1]) * UNIT[m[2]] for m in naps), dur)


def classify(call, dur):
    name = call["name"].lower()
    if name in FILE_TOOLS:
        return "file", 0.0
    # ponytail: a user-approved call counts fully as user wait; approval and run time are not separable
    if name in USER_TOOLS or call.get("asked"):
        return "user", dur
    if name in IDLE_TOOLS or call.get("idle"):
        return "idle", dur
    if name in SHELL_TOOLS:
        return classify_shell(call.get("cmd") or "", dur)
    return "tool", 0.0


def step_latencies(events):
    """events: (ts, is_model, key). A step runs from the last non-model event to its last model event."""
    out, prev, cur = [], None, None
    for when, is_model, key in events:
        if not is_model:
            prev = when
            if cur and cur[0] is None:
                out.append(cur[2] - cur[1])
                cur = None
        elif cur and key == cur[0]:
            cur[2] = when
        else:
            if cur:
                out.append(cur[2] - cur[1])
            cur = [key, when if prev is None else prev, when]
    if cur:
        out.append(cur[2] - cur[1])
    return [s for s in out if s >= MIN_STEP_S]


def analyze(turn, now):
    start = turn["start"]
    waits = {"user": [], "timer": [], "idle": [], "watch": []}
    for kind, a, b in turn["waits"]:
        waits[kind].append((a, b))
    busy, slow = [], []
    for call in turn["calls"]:
        dur = max(0.0, call["end"] - call["start"])
        kind, passive = classify(call, dur)
        if passive:
            waits[kind].append((call["start"], call["start"] + passive))
        if kind == "file":
            continue
        busy.append((call["start"] + passive, call["end"]))
        slow.append((round(dur - passive, 1), call["name"], (call.get("cmd") or "")[:120]))
    clip = lambda spans: [(max(a, start), min(b, now)) for a, b in spans]
    passive_all = clip([s for spans in waits.values() for s in spans])
    passive_s = total(passive_all)
    active = (now - start) - passive_s
    tools_s = total(clip(busy) + passive_all) - passive_s
    steps = sorted(step_latencies(turn["events"]))
    slow.sort(reverse=True)
    out = {"active_s": active, "wall_s": now - start, "tools_s": tools_s, "thinking_s": active - tools_s}
    out.update({f"{k}_wait_s": total(clip(v)) for k, v in waits.items()})
    out = {k: round(v, 1) for k, v in out.items()}
    out.update(
        max_tool_s=slow[0][0] if slow else 0.0,
        tool_calls=len(turn["calls"]),
        steps=len(steps),
        median_step_latency_s=round(steps[len(steps) // 2], 1) if steps else 0.0,
        slow_tools=[s for s in slow[:3] if s[0] >= SLOW_TOOL_S],
    )
    return out


def gate(turn, m):
    """Return the skip reason, or None to fire."""
    if not turn["interactive"]:
        return "non_interactive"
    if m["active_s"] < MIN_ACTIVE_S:
        return "active_under_600s"
    if m["max_tool_s"] < MIN_TOOL_S and m["timer_wait_s"] < MIN_TIMER_S:
        return "thinking_only"
    if m["median_step_latency_s"] >= MAX_MEDIAN_STEP_S:
        return "provider_latency"
    return None


def tail_turn(path, needles, is_start, keep):
    """Parsed records from the latest line that is_start accepts to EOF, reading from the tail."""
    size, chunk = os.path.getsize(path), 1 << 18
    with open(path, "rb") as f:
        while True:
            pos = max(0, size - chunk)
            f.seek(pos)
            data = f.read()
            idx = max(data.rfind(n) for n in needles)
            while idx >= 0:
                line_start = data.rfind(b"\n", 0, idx) + 1
                if line_start or not pos:  # a line cut by the chunk edge is not parseable
                    try:
                        first = json.loads(data[line_start:data.find(b"\n", idx) % (len(data) + 1)])
                    except ValueError:
                        first = None
                    if first is not None and is_start(first):
                        lines = data[line_start:].split(b"\n")[1:]
                        return [first] + [r for r in map(loads, filter(keep, lines)) if r]
                idx = max(data.rfind(n, 0, line_start) for n in needles)
            if not pos:
                return []
            chunk *= 4


def loads(line):
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    return rec if isinstance(rec, dict) else None


def new_turn(key, start, interactive):
    return {"key": key, "start": start, "end": start, "interactive": interactive,
            "calls": [], "waits": [], "events": [(start, False, None)], "reply": []}


def text_of(content):
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content or [] if isinstance(b, dict))


CLAUDE_NEEDLES = (b'"origin":{"kind":"human"', b'"content":"<command-name>')


def claude_is_prompt(rec):
    text = text_of((rec.get("message") or {}).get("content"))
    human = (rec.get("origin") or {}).get("kind") == "human" or text.startswith("<command-name>")
    return rec.get("type") == "user" and human and not rec.get("isMeta") and SENTINEL not in text


def parse_claude(path):
    recs = tail_turn(path, CLAUDE_NEEDLES, claude_is_prompt, lambda ln: b'"timestamp"' in ln)
    if not recs:
        return None
    head = recs[0]
    interactive = not (str(head.get("entrypoint", "")).startswith("sdk") or head.get("isSidechain"))
    turn = new_turn(f"{head.get('sessionId')}:{head.get('uuid')}", ts(head.get("timestamp")), interactive)
    uses, last, wake = {}, turn["start"], False
    for rec in recs[1:]:
        when, kind = ts(rec.get("timestamp")), rec.get("type")
        if when is None or kind not in ("assistant", "user"):
            continue
        msg = rec.get("message") or {}
        blocks = [b for b in msg.get("content") or [] if isinstance(b, dict)] if isinstance(msg.get("content"), list) else []
        if kind == "assistant":
            turn["events"].append((when, True, rec.get("requestRef") or msg.get("id")))
            for b in blocks:
                if b.get("type") == "tool_use":
                    uses[b.get("id")] = (b.get("name", ""), when, b.get("input") or {})
                    wake = wake or b.get("name") == "ScheduleWakeup"
                elif b.get("type") == "text" and b.get("text", "").strip():
                    turn["reply"].append(b["text"])
        else:
            results = [b for b in blocks if b.get("type") == "tool_result" and b.get("tool_use_id") in uses]
            asked = str((rec.get("permissionDecision") or {}).get("source", "")).startswith("user")
            for b in results:
                name, began, args = uses.pop(b["tool_use_id"])
                idle = name == "Poll" and text_of(b.get("content")).startswith("(no pending events)")
                turn["calls"].append({"name": name, "start": began, "end": when, "cmd": args.get("command"),
                                      "asked": asked, "idle": idle})
            if not results:
                # injected entry (notification, wakeup, hook feedback, idle compaction): the agent was stopped
                # before it, so the gap is an idle wait, or a timer wait if a wakeup was scheduled
                turn["waits"].append(("timer" if wake else "idle", last, when))
                wake, turn["reply"] = False, []
            turn["events"].append((when, False, None))
        last = when
        if kind == "assistant" or results:
            turn["end"] = when
    return turn


def codex_is_prompt(rec):
    item = (rec.get("payload") or {}).get("item") or {}
    return item.get("type") == "UserMessage" and SENTINEL not in text_of(item.get("content"))


def codex_interactive(path):
    with open(path, "rb") as f:
        meta = (loads(f.readline()) or {}).get("payload") or {}
    return not (meta.get("source") == "exec" or isinstance(meta.get("source"), dict) or meta.get("parent_thread_id")
                or meta.get("originator") in ("codex_exec", "Claude Code"))


def codex_cmd(payload):
    raw = payload.get("arguments") or payload.get("input") or ""
    args = loads(raw) if isinstance(raw, str) else raw
    cmd = (args or {}).get("cmd") or (args or {}).get("command")
    return " ".join(cmd) if isinstance(cmd, list) else cmd


def parse_codex(path):
    recs = tail_turn(path, (b'"type":"UserMessage"',), codex_is_prompt, lambda ln: b'"response_item"' in ln)
    if not recs:
        return None
    head = recs[0]
    item = head["payload"]["item"]
    turn = new_turn(f"{os.path.basename(path)}:{item.get('id')}", ts(head.get("timestamp")), codex_interactive(path))
    uses = {}
    for rec in recs[1:]:
        when, p = ts(rec.get("timestamp")), rec.get("payload") or {}
        kind = p.get("type", "")
        if when is None:
            continue
        if kind.endswith("_output"):
            if p.get("call_id") in uses:
                name, began, cmd = uses.pop(p["call_id"])
                turn["calls"].append({"name": name, "start": began, "end": when, "cmd": cmd})
            turn["events"].append((when, False, None))
        elif kind == "message" and p.get("role") != "assistant":
            turn["events"].append((when, False, None))
            turn["reply"] = []
        else:
            turn["events"].append((when, True, None))
            if kind.endswith("_call"):
                uses[p.get("call_id")] = (p.get("name") or kind, when, codex_cmd(p))
            elif kind == "message" and text_of(p.get("content")).strip():
                turn["reply"].append(text_of(p.get("content")))
        turn["end"] = when
    return turn


PARSERS = {"claude": parse_claude, "codex": parse_codex}


def fmt(seconds):
    return f"{int(seconds) // 60}m{int(seconds) % 60:02d}s"


def timing(m):
    waits = ", ".join(f"{k} {fmt(m[k + '_wait_s'])}" for k in ("user", "timer", "idle", "watch") if m[k + "_wait_s"] >= 1)
    slow = "; ".join(f"{name} {fmt(s)}" + (f" `{cmd}`" if cmd else "") for s, name, cmd in m["slow_tools"])
    return (f"{fmt(m['active_s'])} active = {fmt(m['tools_s'])} tool calls + {fmt(m['thinking_s'])} model thinking"
            f" ({m['tool_calls']} calls, median model step {m['median_step_latency_s']}s)."
            f" Excluded waits: {waits or 'none'}. Slowest tools: {slow or 'none over 15s'}.")


def log(rec):
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, "events.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_seen():
    try:
        with open(os.path.join(STATE_DIR, "seen.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_seen(seen):
    while len(seen) > SEEN_CAP:
        del seen[next(iter(seen))]  # FIFO: dicts keep insertion order
    tmp = os.path.join(STATE_DIR, "seen.json.tmp")
    with open(tmp, "w") as f:
        json.dump(seen, f)
    os.replace(tmp, os.path.join(STATE_DIR, "seen.json"))


def dropped(pre, final):
    want = set(WORD.findall(pre.lower()))
    return len(want) >= 30 and len(want & set(WORD.findall(final.lower()))) / len(want) < 0.6


def block(reason):
    return {"decision": "block", "reason": reason}


def closing(entry, final, now, base):
    """A later Stop of a turn that already fired: rescue a dropped answer once, then record completion."""
    if entry["state"] == "fired" and dropped(entry.get("pre", ""), final):
        entry["state"] = "rescuing"
        log({**base, "decision": "rescue"})
        return block(RESCUE.format(sentinel=SENTINEL, pre=entry["pre"]))
    rec = {**base, "decision": "complete", "retro_s": round(now - entry["fired_at"], 1)}
    if entry["state"] == "rescuing" or entry.get("rescued"):
        rec["rescued"] = entry["rescued"] = True
    if entry["state"] == "done":
        rec["late"] = True  # a background task woke the turn after the first completion; the last record wins
    entry["state"] = "done"
    entry.pop("pre", None)
    log(rec)
    return None


def run(hook, tool, now):
    base = {"ts": round(now, 1), "tool": tool, "session": hook.get("session_id")}
    if hook.get("agent_id") or hook.get("hook_event_name") == "SubagentStop":
        return log({**base, "decision": "skip", "reason": "non_interactive"})
    turn = PARSERS[tool](hook["transcript_path"])
    if not turn or not turn["interactive"]:
        return log({**base, "decision": "skip", "reason": "non_interactive"})
    base["turn"] = turn["key"]
    final = hook.get("last_assistant_message") or "\n".join(turn["reply"])
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seen = load_seen()
        if turn["key"] in seen:
            out = closing(seen[turn["key"]], final, now, base)
            save_seen(seen)
            return out
        metrics = analyze(turn, now)
        reason = gate(turn, metrics)
        if reason:
            return log({**base, "decision": "skip", "reason": reason, **metrics})
        seen[turn["key"]] = {"state": "fired", "fired_at": now, "pre": final[:12000]}
        save_seen(seen)
    log({**base, "decision": "fire", **metrics})
    return block(RETRO.format(sentinel=SENTINEL, timing=timing(metrics)))


def tool_for(argv, path=""):
    if "--tool" in argv:
        return argv[argv.index("--tool") + 1]
    return "codex" if "/.codex/" in path else "claude"


def dry_run(argv):
    path = argv[argv.index("--dry-run") + 1]
    began = time.perf_counter()
    turn = PARSERS[tool_for(argv, path)](path)
    if not turn:
        print(json.dumps({"decision": "skip:non_interactive", "note": "no user prompt found"}))
        return 0
    metrics = analyze(turn, turn["end"])
    reason = gate(turn, metrics)
    print(json.dumps({**metrics, "decision": f"skip:{reason}" if reason else "fire",
                      "parse_ms": round((time.perf_counter() - began) * 1000, 1)}, indent=1))
    return 0


def main(argv):
    if "--dry-run" in argv:
        return dry_run(argv)
    try:
        hook = json.load(sys.stdin)
        out = run(hook, tool_for(argv, hook.get("transcript_path") or ""), time.time())
        if out:
            print(json.dumps(out))
    except Exception as exc:  # fail-open: a broken retro hook must never block a Stop
        try:
            log({"ts": round(time.time(), 1), "decision": "error", "error": repr(exc)[:300]})
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
