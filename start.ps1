param([int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$marker = Join-Path $PSScriptRoot '.local-runtime'
if (-not (Test-Path -LiteralPath $exe)) {
    if ($env:VOICECLOAK_PYTHON) {
        $exe = $env:VOICECLOAK_PYTHON
    } elseif (Test-Path -LiteralPath $marker) {
        $legacy = Join-Path $PSScriptRoot (Get-Content -LiteralPath $marker -Raw).Trim()
        $exe = & (Join-Path $legacy 'python.ps1')
    } else {
        $exe = 'python'
    }
}
& $exe (Join-Path $PSScriptRoot 'app.py') --port $Port
exit $LASTEXITCODE
