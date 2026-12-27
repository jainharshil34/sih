param(
    [string]$Python = '.venv-sih/Scripts/python.exe',
    [string]$Report = 'figures/deliverables/paired/metrics_S-Vw12.json',
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (-not (Test-Path -LiteralPath $Python)) {
        throw 'Create the .venv-sih environment per README, or supply -Python.'
    }
    if (-not (Test-Path -LiteralPath 'dashboard/node_modules/.bin/vite.cmd')) {
        throw 'Install the locked dashboard dependencies with npm.cmd --prefix dashboard ci.'
    }
    npm.cmd --prefix dashboard run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $serverArgs = @('-m', 'navresilient.app', '--port', $Port)
    if ($Report) {
        if (-not (Test-Path -LiteralPath $Report)) { throw "Benchmark report missing: $Report" }
        $serverArgs += @('--report', $Report)
    }
    & (Resolve-Path -LiteralPath $Python) @serverArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
