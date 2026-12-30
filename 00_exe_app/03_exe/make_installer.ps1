# Compile installer.iss into CADFinder_Setup_<version>.exe with Inno Setup.
# Runs on its own (about a minute) or as the last step of build.ps1.
#   powershell -ExecutionPolicy Bypass -File 00_exe_app\03_exe\make_installer.ps1
# Needs Inno Setup 6: winget install JRSoftware.InnoSetup

param([string]$AppVersion = "1.3.0")
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path (Join-Path $here "CADFinder\CADFinder.exe"))) {
  throw "03_exe\CADFinder\CADFinder.exe not found: run build.ps1 first"
}

# ISCC is not on PATH after a winget install, so look where it actually lands
$iscc = @(
  "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
  "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
  "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { $iscc = (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source }
if (-not $iscc) {
  Write-Host "NO INSTALLER: Inno Setup not found. Install it with:  winget install JRSoftware.InnoSetup"
  return
}

$setup = Join-Path $here "CADFinder_Setup_$AppVersion.exe"
# a setup exe that was just run can still be locked, and ISCC then fails with a bare exit code 2
if (Test-Path $setup) {
  try { Remove-Item $setup -Force -ErrorAction Stop }
  catch { throw "$setup is in use (a running installer?): close it and try again" }
}

& $iscc "/DAppVersion=$AppVersion" (Join-Path $here "installer.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }
& (Join-Path $here "sign.ps1") -Path $setup      # unsigned installers are what SmartScreen flags first
Write-Host "Installer: $setup  ($([int]((Get-Item $setup).Length/1MB)) MB)"
