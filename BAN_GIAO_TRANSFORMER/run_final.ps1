param(
    [string]$Python = (Join-Path $PSScriptRoot '.venv/Scripts/python.exe'),
    [string]$TrainDev = (Join-Path (Split-Path $PSScriptRoot) 'BAN_GIAO_DATA_TRAIN_DEV'),
    [string]$RetrainTest = (Join-Path (Split-Path $PSScriptRoot) 'BAN_GIAO_DATA_RETRAIN_TEST'),
    [string]$Output = '',
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$runArgs = @('-X','utf8','-B',(Join-Path $PSScriptRoot 'src/experiment.py'),'--stage','final','--train-dev',$TrainDev,'--retrain-test',$RetrainTest,'--device',$Device)
if ($Output) { $runArgs += @('--output',$Output) }
if ($Smoke) { $runArgs += '--smoke' }
& $Python @runArgs
if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
