# slow-turn-retro

Stop hook for Claude Code and Codex. After an interactive turn with 10+ minutes of active time, it blocks the Stop once and asks the agent for a short speedup retro: fix the default path, verify, record findings.

Fail-open: any error exits 0 and never blocks a Stop. Pure stdlib Python 3, no dependencies.

## Install (Claude Code)

Add to `~/.claude/settings.json`:

```json
"hooks": {
  "Stop": [
    {
      "hooks": [
        {
          "type": "command",
          "command": "python3 -S /path/to/slow_turn_retro.py --tool claude",
          "timeout": 10
        }
      ]
    }
  ]
}
```

For Codex use `--tool codex`.

## What counts as "slow"

Active time excludes waits on the user and idle tools. The hook fires only when the turn passes all gates (thresholds are constants at the top of `slow_turn_retro.py`):

- active time >= 600 s
- a slow non-file tool call (>= 30 s) or a timer/sleep wait (>= 60 s)
- median model step < 45 s (so slow provider latency does not trigger it)
- interactive session (subagents and `codex exec` are skipped)

Each turn fires at most once. Decisions are logged to `state/events.jsonl`.

## Inspect a transcript

```
python3 slow_turn_retro.py --dry-run TRANSCRIPT.jsonl [--tool claude|codex]
```

Prints the metrics and whether the hook would fire.

## Tests

```
python3 -m unittest discover -s . -p 'test_*.py'
```

## License

MIT, see `LICENSE`.

State directory defaults to `./state` next to the script; override with `SLOW_TURN_RETRO_STATE`.
