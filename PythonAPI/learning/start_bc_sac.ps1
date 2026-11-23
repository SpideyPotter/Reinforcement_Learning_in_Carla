param([string]$RunDirectory='', [switch]$Resume)
$ErrorActionPreference='Stop'
$projectRoot=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python=Join-Path $projectRoot '.venv\Scripts\python.exe'
$active=Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -match 'learning\.(bc_sac_workflow|direct_workflow|rerender_drive|learned_demo|human_record)'
}
if ($active) { throw 'Another learning/rendering/recording process is active. Check its status before starting a second CARLA clock owner.' }
if (-not (Get-Process -Name 'CarlaUE4-Win64-Shipping' -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath (Join-Path $projectRoot 'CarlaUE4.exe') `
      -ArgumentList '-quality-level=Epic','-RenderOffScreen','-ResX=960','-ResY=540','-nosound','-dx12' `
      -WorkingDirectory $projectRoot -WindowStyle Hidden
}
if (-not $RunDirectory) {
    if ($Resume) { throw 'Provide the existing run directory with -RunDirectory when resuming.' }
    $RunDirectory='learning/artifacts/activities/bc-sac-'+(Get-Date -Format 'yyyyMMdd-HHmmss')
}
Push-Location (Join-Path $projectRoot 'PythonAPI')
try {
    $ready=$false
    for ($attempt=0;$attempt -lt 30;$attempt++) {
        & $python -c "import carla; c=carla.Client('127.0.0.1',2000); c.set_timeout(2); c.get_world().get_settings()" 2>$null
        if ($LASTEXITCODE -eq 0) { $ready=$true;break }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { throw 'CARLA did not become ready.' }
    if ($Resume) { & $python -u -m learning.bc_sac_workflow --out $RunDirectory --resume }
    else { & $python -u -m learning.bc_sac_workflow --out $RunDirectory }
} finally { Pop-Location }
