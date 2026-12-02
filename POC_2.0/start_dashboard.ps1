# Portable One-Click Launcher for V.O.I.C.E. POC 2.0 Dashboard
# Works on any machine with Python (venv or system) and Node.js 18+

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $root

# Auto-detect project virtual environment or fall back to PATH python
$py = "python"
foreach ($cand in @(
    (Join-Path $repoRoot ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path -Parent $repoRoot) ".venv\Scripts\python.exe")
)) {
    if (Test-Path $cand) { $py = $cand; break }
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\ml_service'; & '$py' -m uvicorn main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\server'; node standalone_server.mjs"

Write-Host "V.O.I.C.E. POC 2.0 Dashboard -> http://localhost:5000"
Write-Host "FastAPI ML Docs              -> http://127.0.0.1:8000/docs"
