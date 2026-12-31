# Build CADFinder.exe with Nuitka (Python compiled to C: the shipped folder holds no .py source).
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File 00_exe_app\03_exe\build.ps1
# Output: 00_exe_app\03_exe\desktop.dist\  ->  renamed to CADFinder\ (zip it and send it).
# Needs: pip install nuitka pywebview, plus MSVC Build Tools (or Nuitka offers MinGW).

param([string]$AppVersion = "1.5.1")   # the one place the version is written; passed on to the installer

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$app  = Split-Path -Parent $here
$env:PYTHONPATH = "$app\01_code;$app\02_ui"

# --low-memory and a capped job count: Nuitka's optimiser needs several GB and the C stage
# forks one compiler per core, which the OS kills on a 16 GB machine with a browser open.
python -m nuitka `
  --mode=standalone --msvc=latest --assume-yes-for-downloads `
  --low-memory --jobs=6 `
  --include-package=src `
  --include-package=trimesh --include-package-data=trimesh `
  --include-package=gudhi --include-package=robust_laplacian `
  --include-package=faiss --include-package=embreex `
  --include-package=scipy.sparse.csgraph --include-package=scipy.sparse.linalg `
  --include-package=scipy.spatial --include-package=scipy.special `
  --report=nuitka-report.xml `
  --nofollow-import-to=torch,matplotlib,tkinter,pytest,IPython,pandas,sklearn,PIL,lxml `
  --include-data-dir="$app\02_ui\static=static" `
  --noinclude-data-files="static/index.html" --noinclude-data-files="static/app.js" `
  --include-data-files="$app\02_ui\redesign\index.html=redesign/index.html" `
  --include-data-files="$app\02_ui\redesign\*.js=redesign/" `
  --include-data-files="$app\01_code\src\config.toml=src\config.toml" `
  --windows-console-mode=disable `
  --windows-icon-from-ico="$app\02_ui\static\icon.ico" `
  --company-name="Parikalp Solutions Pvt Ltd" --product-name=CADFinder --file-version=$AppVersion --product-version=$AppVersion `
  --file-description="CADFinder CAD part search" `
  --output-filename=CADFinder.exe `
  --output-dir="$here" `
  "$app\02_ui\desktop.py"
if ($LASTEXITCODE -ne 0) { throw "Nuitka failed ($LASTEXITCODE)" }

$dist = Join-Path $here "CADFinder"
# a running copy of the previous build locks its own DLLs; an installed CADFinder is left alone
Get-Process -Name CADFinder -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$dist\*" } | Stop-Process -Force -Confirm:$false
if (Test-Path $dist) {
  Start-Sleep 1
  # released builds are kept: only a rebuild of the same version replaces its folder
  $old = (Get-Item "$dist\CADFinder.exe").VersionInfo.ProductVersion -replace '^(\d+\.\d+\.\d+)\.0$', '$1'
  if ($old -eq $AppVersion) { Remove-Item -Recurse -Force $dist }
  else { Rename-Item $dist "CADFinder_$old" }      # stops here if that folder exists already
}
Rename-Item (Join-Path $here "desktop.dist") "CADFinder"

# Optional code signing: removes "Unknown publisher" and, with an OV/EV certificate,
# the SmartScreen warning. Set CADFINDER_SIGN_PFX (+ CADFINDER_SIGN_PASS) or CADFINDER_SIGN_THUMBPRINT.
& (Join-Path $here "sign.ps1") -Path "$dist\CADFinder.exe"

Write-Host "Built $dist\CADFinder.exe"

# One-file installer (Start menu, uninstaller). Skips with a message if Inno Setup is absent.
& (Join-Path $here "make_installer.ps1") -AppVersion $AppVersion
