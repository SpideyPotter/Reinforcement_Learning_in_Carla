$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Get-Process -Name 'CarlaUE4-Win64-Shipping' -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath (Join-Path $projectRoot 'CarlaUE4.exe') `
        -ArgumentList '-quality-level=Epic','-RenderOffScreen','-ResX=960','-ResY=540','-nosound','-dx12' `
        -WorkingDirectory $projectRoot -WindowStyle Hidden
}
Push-Location (Join-Path $projectRoot 'PythonAPI')
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        & $python -c "import carla; c=carla.Client('127.0.0.1',2000); c.set_timeout(2); c.get_world().get_settings()" 2>$null
        if ($LASTEXITCODE -eq 0) { $ready = $true; break }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { throw 'CARLA did not become ready.' }
    & $python -u -m learning.learned_demo --sac --manifest learning/artifacts/activities/bc-sac-20261122-155742/destination-only-manifest.json --model learning/artifacts/activities/bc-sac-20261122-155742/sac-200000.zip --fullscreen --pick-route --ffb
} finally {
    Pop-Location
}
