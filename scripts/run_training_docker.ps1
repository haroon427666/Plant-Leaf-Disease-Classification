# Train the custom CNN configurations inside the GPU-enabled Docker container.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/run_training_docker.ps1 -Config both
#   powershell -ExecutionPolicy Bypass -File scripts/run_training_docker.ps1 -Config improved -Epochs 1
param(
    [ValidateSet("baseline", "improved", "both")]
    [string]$Config = "both",
    [int]$Epochs = 0,
    [string]$Image = "tf-plant:2.18-gpu"
)
$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dockerArgs = @(
    "run", "--rm", "--gpus", "all",
    "-v", "${projectRoot}:/app",
    "-w", "/app",
    "-e", "TF_CPP_MIN_LOG_LEVEL=2",
    "-e", "PYTHONUNBUFFERED=1",
    $Image,
    "python", "-m", "src.train", "--config", $Config
)
if ($Epochs -gt 0) { $dockerArgs += @("--epochs", "$Epochs") }
Write-Host "Running: docker $($dockerArgs -join ' ')"
& docker @dockerArgs
if ($LASTEXITCODE -ne 0) { throw "Training container exited with code $LASTEXITCODE" }
