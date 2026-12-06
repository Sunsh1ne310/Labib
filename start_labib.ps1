# Start Labib with a public link (Tailscale Funnel).
#   .\start_labib.ps1            with the Pi
#   .\start_labib.ps1 --no-pi    replay only
# The Funnel stays on in the background (also after a reboot) until: tailscale funnel reset

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$ts = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
if (-not $ts) { $ts = "C:\Program Files\Tailscale\tailscale.exe" }

if (Test-Path $ts) {
    $status = & $ts funnel status --json 2>$null | Out-String
    if ($status -notmatch '"AllowFunnel"') {
        Write-Host "Turning on the public link (Tailscale Funnel -> http://127.0.0.1:8000) ..."
        & $ts funnel --bg 127.0.0.1:8000
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Could not turn on the public link. Labib still starts, reachable on your network only."
        }
    }
} else {
    Write-Host "Tailscale not found: no public link. Labib still starts, reachable on your network only."
}

& "$PSScriptRoot\.venv\Scripts\python.exe" -m src.labib.server @args
