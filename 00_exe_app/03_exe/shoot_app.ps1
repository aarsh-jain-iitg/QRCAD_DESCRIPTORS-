# Re-shoot the seven app screenshots the install guide is built from, from the real installed app.
# Run it with CADFinder already open, then rebuild the PDF:  python 03_exe\make_guide.py
#   powershell -ExecutionPolicy Bypass -File 03_exe\shoot_app.ps1
#
# Title is matched on "CADFinder" alone: Windows PowerShell 5.1 reads this file as ANSI,
# so a middle dot in a string literal would not survive.
# The window is sized to 1456x936 so the captures match the ones already in guide_assets\
# (1442x929 inside the frame). Sidebar coordinates below are relative to that capture, so they
# only need revisiting if the sidebar itself changes.

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class App {
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h, int x, int y, int w, int t, bool repaint);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint x, uint y, uint d, IntPtr i);
  [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr h, int attr, out RECT r, int size);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  public static void Click(int x, int y) {
    SetCursorPos(x, y);
    mouse_event(0x0002, 0, 0, 0, IntPtr.Zero);   // LEFTDOWN
    mouse_event(0x0004, 0, 0, 0, IntPtr.Zero);   // LEFTUP
  }
}
"@

# sidebar label -> (x, y) inside the capture
$PAGES = [ordered]@{
  "app_home.png"     = @(44, 291)
  "app_database.png" = @(57, 333)
  "app_search.png"   = @(46, 375)
  "app_batch.png"    = @(64, 417)
  "app_guide.png"    = @(109, 700)
  "app_contact.png"  = @(84, 741)
}

$p = Get-Process -Name CADFinder -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle } | Select-Object -First 1
if (-not $p) { throw "CADFinder is not running: start it first" }
[void][App]::ShowWindow($p.MainWindowHandle, 9)
[void][App]::MoveWindow($p.MainWindowHandle, 40, 40, 1456, 936, $true)
Start-Sleep 1
[void][App]::SetForegroundWindow($p.MainWindowHandle)
Start-Sleep 1

$r = New-Object App+RECT
[void][App]::DwmGetWindowAttribute($p.MainWindowHandle, 9, [ref]$r, 16)   # EXTENDED_FRAME_BOUNDS

foreach ($name in $PAGES.Keys) {
  $xy = $PAGES[$name]
  [App]::Click($r.L + $xy[0], $r.T + $xy[1])
  Start-Sleep -Milliseconds 1200                 # page transition + any 3D view
  & (Join-Path $here "shoot.ps1") -Title "CADFinder" -Out "guide_assets\$name" -MaxWidth 1600 -WaitMs 400
}
Write-Host "Done. Rebuild the PDF with:  python 03_exe\make_guide.py"
