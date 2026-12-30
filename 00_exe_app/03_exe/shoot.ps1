# Capture one window to a PNG for the install guide (03_exe\guide_assets\).
# Usage:  powershell -File shoot.ps1 -Title "CADFinder" -Out guide_assets\app_home.png
#         powershell -File shoot.ps1 -Title "Setup - CADFinder" -Out guide_assets\install_2_welcome.png -MaxWidth 900
#
# GetWindowRect includes the invisible resize border and drop shadow, which captures a strip of
# whatever is behind the window; DwmGetWindowAttribute(DWMWA_EXTENDED_FRAME_BOUNDS = 9) gives the
# bounds the user actually sees. -MaxWidth rejects a capture that is wider than the window should
# be, which is how a mis-timed shot of the whole desktop used to slip through.

param(
  [Parameter(Mandatory = $true)][string]$Title,
  [Parameter(Mandatory = $true)][string]$Out,
  [int]$MaxWidth = 3000,
  [int]$WaitMs = 700
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Win {
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr h, int attr, out RECT r, int size);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
}
"@

$w = Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" } |
     Sort-Object StartTime -Descending | Select-Object -First 1
if (-not $w) { throw "no window whose title contains '$Title'" }

[void][Win]::ShowWindow($w.MainWindowHandle, 9)        # SW_RESTORE, in case it is minimised
[void][Win]::SetForegroundWindow($w.MainWindowHandle)
Start-Sleep -Milliseconds $WaitMs

$r = New-Object Win+RECT
if ([Win]::DwmGetWindowAttribute($w.MainWindowHandle, 9, [ref]$r, 16) -ne 0) {
  throw "DwmGetWindowAttribute failed for '$($w.MainWindowTitle)'"
}
$width  = $r.R - $r.L
$height = $r.B - $r.T
if ($width -le 0 -or $height -le 0) { throw "window has no size" }
if ($width -gt $MaxWidth) { throw "captured $width px wide, over -MaxWidth ${MaxWidth}: wrong window in front?" }

$bmp = New-Object System.Drawing.Bitmap $width, $height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size)
$g.Dispose()

$full = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $PSScriptRoot $Out }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $full) | Out-Null
$bmp.Save($full, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
"{0}  {1}x{2}  <- '{3}'" -f $full, $width, $height, $w.MainWindowTitle
