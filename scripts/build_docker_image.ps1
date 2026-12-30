# Build the derived TensorFlow 2.18 GPU training image for this project.
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File scripts/build_docker_image.ps1
$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $projectRoot
try {
    Write-Host "Building image tf-plant:2.18-gpu from $projectRoot\Dockerfile ..."
    docker build -t tf-plant:2.18-gpu .
    if ($LASTEXITCODE -ne 0) { throw "docker build failed with exit code $LASTEXITCODE" }
    Write-Host "Image built: tf-plant:2.18-gpu"
} finally {
    Pop-Location
}
