param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $ProjectRoot
try {
    if (-not $Python) {
        $VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        if (Test-Path $VenvPython) { $Python = $VenvPython } else { $Python = "python" }
    }
    & $Python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python -m src.train --dataset synthetic --num-clients 4 --malicious-clients 1 `
        --rounds 2 --local-epochs 1 --batch-size 32 --synthetic-train 400 --synthetic-test 160 `
        --attack backdoor --backdoor-ratio 0.3 --backdoor-patch 4 --backdoor-update-scale 1 `
        --aggregation fedtrust --seed 0 --device cpu --results-dir results/smoke `
        --run-name synthetic_backdoor_fedtrust --overwrite
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python -m src.train --dataset synthetic --num-clients 4 --malicious-clients 1 `
        --rounds 2 --local-epochs 1 --batch-size 32 --synthetic-train 400 --synthetic-test 160 `
        --attack update --update-mode scale --update-scale 5 --aggregation fedavg --seed 0 `
        --device cpu --results-dir results/smoke --run-name synthetic_update_fedavg --overwrite
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "Smoke test passed: look in results/smoke for metrics.csv and summary.json."
}
finally {
    Pop-Location
}
