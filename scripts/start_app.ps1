[CmdletBinding()]
param(
    [ValidateSet("local", "trusted", "demo")]
    [string]$FrontendMode = $(if ($env:DOCINTEL_FRONTEND_MODE) { $env:DOCINTEL_FRONTEND_MODE } else { "local" }),
    [string]$DataDir = $env:DATA_DIR,
    [string]$PostgresPort = $env:POSTGRES_PORT,
    [string]$ClamavTimeoutSeconds = $env:CLAMAV_TIMEOUT_SECONDS,
    [string]$PaddleVlEnabled = $env:PADDLE_VL_ENABLED,
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Pinned virtual environment interpreter not found: $VenvPython"
}

& $VenvPython -B -c "import sys; from pydantic_settings.exceptions import SettingsError; print('Verified Python:', sys.executable)"
if ($LASTEXITCODE -ne 0) {
    throw "Virtual environment dependency check failed."
}

if (-not (Test-Path (Join-Path $RepoRoot ".env"))) {
    Write-Warning "Local .env file was not found. Copy .env.example to .env and configure required credentials before intake or storage."
}

if ($DataDir) { $env:DATA_DIR = $DataDir }
if ($PostgresPort) { $env:POSTGRES_PORT = $PostgresPort }
if ($ClamavTimeoutSeconds) { $env:CLAMAV_TIMEOUT_SECONDS = $ClamavTimeoutSeconds }
if ($PaddleVlEnabled) { $env:PADDLE_VL_ENABLED = $PaddleVlEnabled }
$env:DOCINTEL_FRONTEND_MODE = $FrontendMode

if ($FrontendMode -eq "trusted") {
    $currentUser = (& whoami).Trim().ToLowerInvariant()
    if (-not $currentUser.EndsWith("\docintelruntime")) {
        throw "DOCINTEL_FRONTEND_MODE=trusted requires the dedicated restricted Windows account (*\DocIntelRuntime). Current user: $currentUser"
    }
}

function Test-LoopbackPort {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if ($async.AsyncWaitHandle.WaitOne(500)) {
            $client.EndConnect($async)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

$pgPortNum = if ($env:POSTGRES_PORT) { [int]$env:POSTGRES_PORT } else { 5432 }
$clamPortNum = if ($env:CLAMAV_PORT) { [int]$env:CLAMAV_PORT } else { 3310 }
$neoPortNum = if ($env:NEO4J_BOLT_PORT) { [int]$env:NEO4J_BOLT_PORT } else { 7687 }

Write-Host ("Service check - PostgreSQL (127.0.0.1:{0}): {1}" -f $pgPortNum, $(if (Test-LoopbackPort $pgPortNum) { "reachable" } else { "not listening" }))
Write-Host ("Service check - ClamAV (127.0.0.1:{0}): {1}" -f $clamPortNum, $(if (Test-LoopbackPort $clamPortNum) { "reachable" } else { "not listening" }))
Write-Host ("Service check - Neo4j Bolt (127.0.0.1:{0}): {1}" -f $neoPortNum, $(if (Test-LoopbackPort $neoPortNum) { "reachable" } else { "not listening" }))

$backendArgs = @("-B", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$ApiPort", "--workers", "1")
$frontendArgs = @(
    "-B", "-m", "streamlit", "run", "frontend/streamlit_app.py",
    "--server.address", "127.0.0.1",
    "--server.port", "$UiPort",
    "--server.headless", "true",
    "--browser.gatherUsageStats", "false",
    "--theme.base", "light",
    "--theme.primaryColor", "#174EBE"
)

if ($DryRun) {
    Write-Host "DryRun - Backend command: $VenvPython $($backendArgs -join ' ')"
    Write-Host "DryRun - Frontend command: $VenvPython $($frontendArgs -join ' ')"
    exit 0
}

$apiProcess = Start-Process -FilePath $VenvPython -ArgumentList $backendArgs -WorkingDirectory $RepoRoot -PassThru
$apiReady = $false
for ($i = 0; $i -lt 60; $i++) {
    if ($apiProcess.HasExited) {
        throw "FastAPI exited prematurely with code $($apiProcess.ExitCode)."
    }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/health" -TimeoutSec 2
        if ($health.status -eq "ok") {
            $apiReady = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $apiReady) {
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    throw "FastAPI did not respond healthy on http://127.0.0.1:$ApiPort/health within 30 seconds."
}
Write-Host "FastAPI healthy at http://127.0.0.1:$ApiPort/health (PID $($apiProcess.Id))."

$uiProcess = Start-Process -FilePath $VenvPython -ArgumentList $frontendArgs -WorkingDirectory $RepoRoot -PassThru
$uiReady = $false
for ($i = 0; $i -lt 60; $i++) {
    if ($uiProcess.HasExited) {
        Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
        throw "Streamlit exited prematurely with code $($uiProcess.ExitCode)."
    }
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$UiPort/_stcore/health" -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $uiReady = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $uiReady) {
    Stop-Process -Id $uiProcess.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    throw "Streamlit did not respond healthy on http://127.0.0.1:$UiPort/_stcore/health within 30 seconds."
}

Write-Host "Streamlit ready at http://127.0.0.1:$UiPort (PID $($uiProcess.Id), mode=$FrontendMode)."
if ($FrontendMode -eq "local") {
    Write-Host "Approve the browser session from a trusted local terminal using the browser_access command shown in the UI."
}
