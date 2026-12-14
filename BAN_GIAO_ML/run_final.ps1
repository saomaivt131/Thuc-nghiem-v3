param(
    [string]$Python = "python",
    [string]$TrainDev = (Join-Path $PSScriptRoot "../BAN_GIAO_DATA_TRAIN_DEV"),
    [string]$RetrainTest = (Join-Path $PSScriptRoot "../BAN_GIAO_DATA_RETRAIN_TEST"),
    [string]$Output = "",
    [switch]$Smoke
)
$ErrorActionPreference = "Stop"
$runArgs = @("-X", "utf8", "-B", (Join-Path $PSScriptRoot "run_compact.py"), "--stage", "final", "--train-dev", $TrainDev, "--retrain-test", $RetrainTest)
if ($Output) { $runArgs += @("--output", $Output) }
if ($Smoke) { $runArgs += "--smoke" }
& $Python @runArgs
if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
