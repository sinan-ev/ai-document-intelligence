[CmdletBinding()]
param(
    [ValidateSet("local", "trusted", "demo")]
    [string]$FrontendMode = $(if ($env:DOCINTEL_FRONTEND_MODE) { $env:DOCINTEL_FRONTEND_MODE } else { "local" }),
    [string]$DataDir = $env:DATA_DIR,
    [string]$PostgresPort = $env:POSTGRES_PORT,
    [string]$ClamavTimeoutSeconds = $env:CLAMAV_TIMEOUT_SECONDS,
    [string]$PaddleVlEnabled = $env:PADDLE_VL_ENABLED,
    [string]$ScannerOverrideCompose = $env:DOCINTEL_SCANNER_COMPOSE,
    [switch]$RequireScannerOverride,
    [switch]$SkipDocker,
    [switch]$SkipGraph,
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501,
    [switch]$CheckOnly,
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

$EnvFile = Join-Path $RepoRoot ".env"
if (-not (Test-Path $EnvFile)) {
    throw "Local .env file was not found at $EnvFile. Copy .env.example to .env and configure required credentials first."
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

if (-not $ScannerOverrideCompose -and $env:DATA_DIR) {
    $candidateOverride = Join-Path $env:DATA_DIR "evidence\financial-scanner-preflight\compose.scanner.yaml"
    if (Test-Path $candidateOverride) {
        $ScannerOverrideCompose = $candidateOverride
    }
}
if ($ScannerOverrideCompose -and -not (Test-Path $ScannerOverrideCompose)) {
    throw "Configured scanner override Compose file was not found: $ScannerOverrideCompose"
}
$requiresOverride = $RequireScannerOverride -or [bool]$ScannerOverrideCompose
if ($RequireScannerOverride -and -not $ScannerOverrideCompose) {
    throw "The financial scanner override is required, but no scanner override Compose file was supplied or found under DATA_DIR."
}
if ($requiresOverride) {
    $timeoutVal = 0.0
    if (-not $env:CLAMAV_TIMEOUT_SECONDS -or -not [double]::TryParse($env:CLAMAV_TIMEOUT_SECONDS, [ref]$timeoutVal) -or $timeoutVal -lt 420) {
        throw "CLAMAV_TIMEOUT_SECONDS must be at least 420 when the financial scanner override is required (current: '$($env:CLAMAV_TIMEOUT_SECONDS)')."
    }
    $requiredClamDirectives = @(
        "MaxScanTime 360000", "MaxScanSize 1024M", "StreamMaxLength 64M", "MaxFileSize 64M",
        "AlertExceedsMax yes", "AlertEncryptedArchive yes", "AlertEncryptedDoc yes"
    )
    $composeOverrideText = Get-Content $ScannerOverrideCompose -Raw
    if ($composeOverrideText -notmatch "target:\s*/etc/clamav/clamd\.conf" -or $composeOverrideText -notmatch "read_only:\s*true") {
        throw "Scanner override Compose file mismatch: expected read-only mount to /etc/clamav/clamd.conf in '$ScannerOverrideCompose'."
    }
    $overrideConfPath = Join-Path (Split-Path $ScannerOverrideCompose -Parent) "clamd.conf"
    if (-not (Test-Path $overrideConfPath)) {
        throw "Approved scanner override clamd.conf not found at '$overrideConfPath'."
    }
    $overrideConfText = Get-Content $overrideConfPath -Raw
    foreach ($requiredDirective in $requiredClamDirectives) {
        if ($overrideConfText -notmatch "(?m)^$([regex]::Escape($requiredDirective))\s*$") {
            throw "Scanner override file mismatch: missing '$requiredDirective' in '$overrideConfPath'."
        }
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

$composeArgs = @("compose", "--env-file", $EnvFile, "-f", (Join-Path $RepoRoot "compose.yaml"))
if ($ScannerOverrideCompose) {
    $composeArgs += @("-f", $ScannerOverrideCompose)
}
$composeArgs += @("--profile", "scanner")
if (-not $SkipGraph) {
    $composeArgs += @("--profile", "graph")
}
$requiredServices = if ($SkipGraph) { @("postgres", "clamav") } else { @("postgres", "clamav", "neo4j") }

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
    if (-not $SkipDocker) {
        Write-Host "DryRun - Docker command (missing services only, --no-recreate): docker $($composeArgs -join ' ') up -d --no-recreate <missing-services>"
    }
    Write-Host "DryRun - Backend command: $VenvPython $($backendArgs -join ' ')"
    Write-Host "DryRun - Frontend command: $VenvPython $($frontendArgs -join ' ')"
    exit 0
}

$dockerVerified = $false
if (-not $SkipDocker) {
    $dockerAvailable = $false
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & docker info *> $null
        $dockerAvailable = ($LASTEXITCODE -eq 0)
    } catch {
        $dockerAvailable = $false
    } finally {
        $ErrorActionPreference = $prevPref
    }

    if ($dockerAvailable) {
        $toStart = @()
        foreach ($svc in $requiredServices) {
            $cid = (& docker @composeArgs ps -q $svc | Select-Object -First 1)
            if ($cid) { $cid = $cid.Trim() }
            if ($cid) {
                $running = (& docker inspect --format "{{.State.Running}}" $cid).Trim()
                if ($running -eq "true") {
                    Write-Host "Docker service '$svc' is already running (preserved without recreating)."
                    continue
                }
            }
            $toStart += $svc
        }

        if ($toStart.Count -gt 0) {
            Write-Host "Starting stopped/missing Docker services ($($toStart -join ', '))..."
            & docker @composeArgs up -d --no-recreate @toStart
            if ($LASTEXITCODE -ne 0) {
                throw "docker compose up -d --no-recreate failed with exit code $LASTEXITCODE."
            }
        }

        $deadline = (Get-Date).AddSeconds(180)
        while ($true) {
            $unhealthy = @()
            foreach ($svc in $requiredServices) {
                $cid = (& docker @composeArgs ps -q $svc | Select-Object -First 1)
                if ($cid) { $cid = $cid.Trim() }
                if (-not $cid) {
                    $unhealthy += "${svc}:missing"
                    continue
                }
                $health = (& docker inspect --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}" $cid).Trim()
                if ($health -ne "healthy" -and $health -ne "running") {
                    $unhealthy += "${svc}:${health}"
                }
            }
            if ($unhealthy.Count -eq 0) {
                break
            }
            if ((Get-Date) -ge $deadline) {
                throw "Docker services did not become healthy in time: $($unhealthy -join ', ')"
            }
            Start-Sleep -Seconds 3
        }
        Write-Host "Docker services healthy ($($requiredServices -join ', '))."

        $clamCid = (& docker @composeArgs ps -q clamav | Select-Object -First 1)
        if ($clamCid) {
            $clamMounts = (& docker inspect --format '{{range .Mounts}}{{.Destination}}={{.Source}}(rw={{.RW}})|{{end}}' $clamCid.Trim())
            $clamMount = ($clamMounts -split '\|' | Where-Object { $_ -like '/etc/clamav/clamd.conf=*' } | Select-Object -First 1) -replace '^/etc/clamav/clamd\.conf=', ''
            Write-Host "ClamAV active config mount: $clamMount"
            if ($requiresOverride) {
                if ($clamMount -notmatch "financial-scanner-preflight[/\\]clamd\.conf\(rw=false\)$") {
                    throw "Active ClamAV container mount mismatch: '$clamMount'. Expected read-only approved override ($ScannerOverrideCompose). Recreate only with explicit approval."
                }
                $clamConfText = (& docker exec $clamCid.Trim() cat /etc/clamav/clamd.conf) -join "`n"
                foreach ($requiredDirective in $requiredClamDirectives) {
                    if ($clamConfText -notmatch "(?m)^$([regex]::Escape($requiredDirective))\s*$") {
                        throw "Active ClamAV configuration mismatch: missing '$requiredDirective' inside running container."
                    }
                }
                Write-Host "ClamAV override verified: MaxScanTime 360000, MaxScanSize 1024M, fail-closed limits active."
            }
        }
        $dockerVerified = $true
    } else {
        Write-Host "Docker Engine CLI unavailable in this session; verifying pre-started loopback services..."
    }
}

if ($requiresOverride -and -not $dockerVerified) {
    Write-Host "ClamAV override file verified ($overrideConfPath, CLAMAV_TIMEOUT_SECONDS=$($env:CLAMAV_TIMEOUT_SECONDS)); Docker CLI unavailable so container mount must be pre-verified from a Docker-authorized shell."
}

if (-not (Test-LoopbackPort $pgPortNum)) {
    throw "PostgreSQL is not reachable on 127.0.0.1:$pgPortNum. Start Docker Compose or set POSTGRES_PORT to the active host port."
}
if (-not (Test-LoopbackPort $clamPortNum)) {
    throw "ClamAV is not reachable on 127.0.0.1:$clamPortNum. Start Docker Compose scanner profile before launching."
}
if ((-not $SkipGraph) -and (-not (Test-LoopbackPort $neoPortNum))) {
    Write-Warning "Neo4j Bolt is not reachable on 127.0.0.1:$neoPortNum. Graph indexing/retrieval requires the graph profile."
}

Write-Host "Service check - PostgreSQL (127.0.0.1:$pgPortNum): reachable"
Write-Host "Service check - ClamAV (127.0.0.1:$clamPortNum): reachable"
& $VenvPython -B -c "from app.core.config import load_settings; from app.security.clamav import ClamAV; s = load_settings(); r = ClamAV(s.clamav_host, s.clamav_port, s.clamav_timeout_seconds, s.clamav_max_signature_age_hours).readiness(); print(f'ClamAV readiness verified: {r.engine_version} db={r.database_version} timeout={s.clamav_timeout_seconds}s')"
if ($LASTEXITCODE -ne 0) {
    throw "ClamAV readiness or signature freshness check failed."
}
if (-not $SkipGraph) {
    Write-Host ("Service check - Neo4j Bolt (127.0.0.1:{0}): {1}" -f $neoPortNum, $(if (Test-LoopbackPort $neoPortNum) { "reachable" } else { "not listening" }))
}

if ($CheckOnly) {
    Write-Host "CheckOnly complete: all service and scanner override checks passed."
    exit 0
}

if (Test-LoopbackPort $ApiPort) {
    throw "Port $ApiPort is already in use. Stop the existing FastAPI process or pass -ApiPort."
}
if (Test-LoopbackPort $UiPort) {
    throw "Port $UiPort is already in use. Stop the existing Streamlit process or pass -UiPort."
}

$apiProcess = Start-Process -FilePath $VenvPython -ArgumentList $backendArgs -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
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

$uiProcess = Start-Process -FilePath $VenvPython -ArgumentList $frontendArgs -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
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
