# Labib Public Link Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the laptop's Labib server at a public HTTPS link with Tailscale Funnel, with a one-command start.

**Architecture:** No change to the mission. A start script turns the Funnel on (background, 443 → `http://127.0.0.1:8000`) and starts the server; the server prints the public URL read from `tailscale funnel status --json`.

**Tech Stack:** Python 3.12 (`.venv`), PowerShell 5.1, Tailscale CLI 1.106.4 (`C:\Program Files\Tailscale\tailscale.exe`).

**Spec:** `docs/superpowers/specs/2026-12-06-labib-public-link-design.md`

## Global Constraints

- No git commits (CLAUDE.md).
- Funnel target must be `http://127.0.0.1:8000` (docs: only `http://127.0.0.1` proxies are supported).
- Public port 443 only. Off switch: `tailscale funnel reset`.
- No access code, no queue (user decision).

## Review Focus

1. Tailscale CLI missing or not logged in: the server must still start and print the local addresses. Test: `test_funnel_url_none_when_cli_fails`.
2. Funnel config present but not public (serve only): no public URL printed. Test: `test_funnel_url_requires_allow_funnel`.
3. The start script run twice: must not add a second Funnel or fail. Checked by running it twice.

---

### Task 1: Public URL in the startup message

**Files:**
- Modify: `src/labib/server.py` (`_addresses`, new `funnel_url`)
- Test: `tests/test_labib.py`

**Interfaces:**
- Produces: `funnel_url(run=subprocess.run) -> str | None`. Runs `tailscale funnel status --json` (tries `tailscale`, then `C:\Program Files\Tailscale\tailscale.exe`). Returns `https://<host>` for the first key `<host>:443` whose `AllowFunnel` value is true; otherwise `None`. Any OSError, timeout, non-zero exit or invalid JSON gives `None`.
- `_addresses(port)` puts `"<url>   (public link: anyone can open it)"` first when `funnel_url()` is not `None`.

- [ ] **Step 1:** Write the failing tests:
  - `test_funnel_url_reads_status`: the fake returns `{"AllowFunnel": {"soula.tail5e07c2.ts.net:443": true}, "Web": {...}}`. Expect `https://soula.tail5e07c2.ts.net`.
  - `test_funnel_url_requires_allow_funnel`: the fake returns `{"Web": {"soula.tail5e07c2.ts.net:443": {}}}`. Expect `None`.
  - `test_funnel_url_none_when_cli_fails`: the fake raises `OSError`, then returns exit code 1, then returns `"not json"`. Expect `None` each time.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_labib.py -q -k funnel`. Expected: FAIL (no `funnel_url`).
- [ ] **Step 3:** Implement `funnel_url` and use it in `_addresses`.
- [ ] **Step 4:** Run the same command. Expected: PASS. Then run the full suite. Expected: all pass.

### Task 2: Start script, Funnel on, README

**Files:**
- Create: `start_labib.ps1`
- Modify: `README.md` (new section "Share a public link")

- [ ] **Step 1:** Write `start_labib.ps1`:
  - Find the Tailscale CLI.
  - If `tailscale funnel status --json` has no `AllowFunnel` entry, run `tailscale funnel --bg 127.0.0.1:8000`. If that fails, print the reason and still start the server.
  - Then run `.venv\Scripts\python -m src.labib.server`, passing any arguments through.
- [ ] **Step 2:** Run `tailscale funnel --bg 127.0.0.1:8000` once. Expected: either the public URL, or a link asking the account owner to enable Funnel. **The user approves it in the browser.**
- [ ] **Step 3:** Once enabled, run `tailscale funnel status --json`. Expected: an `AllowFunnel` entry for `soula.tail5e07c2.ts.net:443`. Confirm that the key format matches the Task 1 parser. If it does not, fix the parser and its test fixture (RED → GREEN).
- [ ] **Step 4:** Start the server in `--no-pi` mode and fetch `https://soula.tail5e07c2.ts.net/api/state` from the laptop. Expected: 200 with `phase`. DNS may take up to 10 minutes. Stop the test server.
- [ ] **Step 5:** Run `start_labib.ps1` twice. The second run must not add another Funnel. Stop the server after each run.
- [ ] **Step 6:** README section: start command, the link, the one-time approval, keeping the laptop awake, the off switch, and that saved scans are public.
