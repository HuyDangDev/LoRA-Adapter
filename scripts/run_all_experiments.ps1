# Run all 6 adapter experiments sequentially (RTX 5060 Ti 15GB)
# Usage: .\scripts\run_all_experiments.ps1
#        .\scripts\run_all_experiments.ps1 -SmokeTest

param(
    [switch]$SmokeTest
)

$experiments = @(
    "configs/experiments/qwen2.5-1.5b_lora.yaml",
    "configs/experiments/qwen2.5-1.5b_dora.yaml",
    "configs/experiments/qwen2.5-1.5b_tinylora.yaml",
    "configs/experiments/qwen2.5-3b_lora.yaml",
    "configs/experiments/qwen2.5-3b_dora.yaml",
    "configs/experiments/qwen2.5-3b_tinylora.yaml"
)

$extraArgs = @()
if ($SmokeTest) {
    $extraArgs += "--max_steps", "60"
}

foreach ($config in $experiments) {
    Write-Host "`n========================================" -ForegroundColor Cyan
    Write-Host "Running: $config" -ForegroundColor Cyan
    Write-Host "========================================`n" -ForegroundColor Cyan
    python train_unsloth.py --config $config @extraArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $config" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host "`nAll 6 experiments completed." -ForegroundColor Green
