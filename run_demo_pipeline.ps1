param(
    [switch]$UsePytestEnv,
    [string]$Python = "python"
)

$ErrorActionPreference = 'Stop'
$previousMode = $env:RETAIL_RUNTIME_MODE
$previousPytestSetting = $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD

Push-Location $PSScriptRoot
try {
    $env:RETAIL_RUNTIME_MODE = "demo"
    if ($UsePytestEnv) {
        $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
    }

    & $Python -m src.orchestrator
    if ($LASTEXITCODE -ne 0) {
        throw "Demo pipeline exited with code $LASTEXITCODE."
    }
} finally {
    $env:RETAIL_RUNTIME_MODE = $previousMode
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = $previousPytestSetting
    Pop-Location
}
