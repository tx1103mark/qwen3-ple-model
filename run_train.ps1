param(
    [Parameter(Mandatory = $true)]
    [string]$TrainFile,

    [Parameter(Mandatory = $true)]
    [string]$TokenizerPath,

    [string]$EvalFile = "",
    [string]$ModelPath = "",
    [string]$ConfigPath = "qwen3-0.6b/config.json",
    [string]$OutputDir = "outputs\ple-run",
    [int]$PleDim = 64,
    [int]$BatchSize = 1,
    [int]$EvalBatchSize = 1,
    [int]$GradAccum = 8,
    [int]$MaxLength = 512,
    [int]$NumEpochs = 1,
    [int]$MaxTrainSteps = 0,
    [int]$EvalEvery = 50,
    [int]$SaveEvery = 200,
    [double]$LearningRate = 2e-5,
    [switch]$GradientCheckpointing,
    [switch]$TrainNewParamsOnly,
    [switch]$Shuffle,
    [switch]$Bf16
)

$ErrorActionPreference = "Stop"

$command = @(
    "python",
    "train.py",
    "--train-file", $TrainFile,
    "--tokenizer-path", $TokenizerPath,
    "--output-dir", $OutputDir,
    "--hidden-size-per-layer-input", $PleDim,
    "--batch-size", $BatchSize,
    "--eval-batch-size", $EvalBatchSize,
    "--gradient-accumulation-steps", $GradAccum,
    "--max-length", $MaxLength,
    "--num-epochs", $NumEpochs,
    "--max-train-steps", $MaxTrainSteps,
    "--eval-every", $EvalEvery,
    "--save-every", $SaveEvery,
    "--learning-rate", $LearningRate
)

if ($EvalFile) {
    $command += @("--eval-file", $EvalFile)
}

if ($ModelPath) {
    $command += @("--model-path", $ModelPath)
} else {
    $command += @("--config-path", $ConfigPath)
}

if ($GradientCheckpointing) {
    $command += "--gradient-checkpointing"
}

if ($TrainNewParamsOnly) {
    $command += "--train-new-params-only"
}

if ($Shuffle) {
    $command += "--shuffle"
}

if ($Bf16) {
    $command += "--bf16"
}

Write-Host "[run] $($command -join ' ')"
& $command[0] $command[1..($command.Length - 1)]
