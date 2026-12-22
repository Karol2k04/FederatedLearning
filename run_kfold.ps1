# 5-fold cross-validation for federated learning.
# Starts federated learning 15 times: 3 models x 5 folds.
#
# Run (PowerShell):  .\run_kfold.ps1
# Only one model:    .\run_kfold.ps1 -Models mlp
# If PowerShell blocks scripts:  powershell -ExecutionPolicy Bypass -File .\run_kfold.ps1
#
# Results: results/fl/<date>_<model>_fold<number>of5

param([string[]]$Models = @("rf", "logreg", "mlp"))

Set-Location $PSScriptRoot

# Build the image once, before the loop.
docker compose --profile fl build
if ($LASTEXITCODE -ne 0) { throw "Building the image failed" }

Remove-Item Env:HOLDOUT -ErrorAction SilentlyContinue  # FOLD and HOLDOUT cannot be used together

try {
    foreach ($model in $Models) {
        foreach ($fold in 0, 1, 2, 3, 4) {
            Write-Host "`n===== model: $model, fold: $fold =====" -ForegroundColor Cyan
            $env:FL_MODEL = $model
            $env:FOLD = $fold

            # Show only the log of the server.
            docker compose --profile fl up --attach fl-server
            if ($LASTEXITCODE -ne 0) { throw "Failed: $model, fold $fold" }
        }
    }
}
finally {
    # Remove the settings, so the next normal run is not a k-fold run.
    Remove-Item Env:FL_MODEL, Env:FOLD -ErrorAction SilentlyContinue
}
