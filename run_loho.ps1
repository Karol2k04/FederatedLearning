# Leave one hospital out (LOHO), federated version.
# Starts federated learning 12 times: 3 models x 4 held-out hospitals.
#
# Run (PowerShell):  .\run_loho.ps1
# If PowerShell blocks scripts:  powershell -ExecutionPolicy Bypass -File .\run_loho.ps1
#
# Results: results/fl/<date>_<model>_holdout-<hospital>

Set-Location $PSScriptRoot

# Build the image once, before the loop.
docker compose --profile fl build
if ($LASTEXITCODE -ne 0) { throw "Building the image failed" }

Remove-Item Env:FOLD -ErrorAction SilentlyContinue  # FOLD and HOLDOUT cannot be used together

try {
    foreach ($model in "rf", "logreg", "mlp") {
        foreach ($hospital in "hospital-a", "hospital-b", "hospital-c", "hospital-d") {
            Write-Host "`n===== model: $model, held-out: $hospital =====" -ForegroundColor Cyan
            $env:FL_MODEL = $model
            $env:HOLDOUT = $hospital

            # Show only the log of the server.
            docker compose --profile fl up --attach fl-server
            if ($LASTEXITCODE -ne 0) { throw "Failed: $model, $hospital" }
        }
    }
}
finally {
    # Remove the settings, so the next normal run is not a LOHO run.
    Remove-Item Env:FL_MODEL, Env:HOLDOUT -ErrorAction SilentlyContinue
}
