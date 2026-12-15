# Start the "MuJoCo From Scratch" course website and open it in your browser.
#
# Usage (from anywhere):
#   & "path\to\mujoco-from-scratch\start-course.ps1"
# or from this folder:
#   .\start-course.ps1            # default port 8765
#   .\start-course.ps1 -Port 9000
#   .\start-course.ps1 -NoBrowser
#
# Stop the server with Ctrl+C (or close the window).

param(
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root   = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$site   = Join-Path $root 'site'
$url    = "http://localhost:$Port/"

if (-not (Test-Path $python)) {
    Write-Host "Python venv not found at $python" -ForegroundColor Red
    Write-Host "Create it first (needs uv):  uv venv --python 3.12 .venv ; uv pip install --python .venv\Scripts\python.exe mujoco"
    exit 1
}

# Already running? Then just open the page.
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Host "Something is already serving on port $Port - opening $url" -ForegroundColor Yellow
    if (-not $NoBrowser) { Start-Process $url }
    exit 0
}

Write-Host "MuJoCo From Scratch -> $url" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray

if (-not $NoBrowser) {
    # Open the browser a moment after the server starts.
    Start-Job -ScriptBlock { param($u) Start-Sleep -Seconds 1; Start-Process $u } -ArgumentList $url | Out-Null
}

& $python -m http.server $Port --bind 127.0.0.1 --directory $site
