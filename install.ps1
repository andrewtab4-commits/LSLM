# LSLM installer for Windows. Easiest: double-click install.bat. Add -yes / --yes to skip the questions.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$uv = $null
$cmd = Get-Command uv -ErrorAction SilentlyContinue
if ($cmd) { $uv = $cmd.Source }
$local = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
if (-not $uv -and (Test-Path $local)) { $uv = $local }
if (-not $uv) {
    Write-Host "LSLM needs uv, a small tool that sets up Python for it (https://docs.astral.sh/uv/)."
    if ($args -notcontains "--yes") {
        $a = Read-Host "Install uv now? [Y/n]"
        if ($a -match "^[nN]") { Write-Host "Install uv, then run install.bat again."; exit 1 }
    }
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $uv = $local
}
& $uv run python scripts/install.py @args
exit $LASTEXITCODE
