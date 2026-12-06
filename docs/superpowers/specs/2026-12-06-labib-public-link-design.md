# Labib public link (Tailscale Funnel) — short design

Date: 2026-12-06. Status: approved by the user.

## Intent
Anyone who opens one public link can use the Labib phone app and run a real scan with the Pi camera, exactly as from the laptop.

## Approaches
- **Tailscale Funnel on the laptop (chosen).** The laptop keeps running the Labib server and keeps reaching the Pi over SSH (Tailscale); Funnel publishes `https://soula.tail5e07c2.ts.net` → `http://127.0.0.1:8000`. Free, no new code on the Pi. Cost: the laptop must stay on, awake and online.
- Heroku + Vercel (rejected): neither can reach the Pi inside the tailnet (the Pi would need an outbound agent), the detector does not fit Vercel functions and runs CPU-only on Heroku, Heroku has no free tier.

## Decisions
- One link serves app and API; no Vercel copy.
- No access code and no queue: one user at a time (user decision).
- Saved scans become viewable by anyone with the link (accepted).

## Build
1. `start_labib.ps1` (project root): enables the Funnel in the background on port 443 → `127.0.0.1:8000` if it is not on yet, then starts the Labib server with the project's Python.
2. `src/labib/server.py`: the startup message also prints the public Funnel URL when one is active.
3. README: "Share a public link" (start, first-time approval, switch off with `tailscale funnel reset`, laptop must stay awake).

Funnel commands (Tailscale docs kb/1223, kb/1311): `tailscale funnel --bg <target>`, `tailscale funnel status`, `tailscale funnel reset`. First run asks the account owner to enable Funnel and HTTPS certificates in a web page. Public DNS can take up to 10 minutes.

## Testing
- Unit test: the public URL is read from `tailscale funnel status --json`.
- The public URL serves the app and `/api/state` (checked from the laptop).
- User: phone on mobile data opens the link and runs a short scan.
