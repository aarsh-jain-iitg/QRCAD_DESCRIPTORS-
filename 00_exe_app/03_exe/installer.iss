; CADFinder installer (Inno Setup 6). Build with 03_exe\make_installer.ps1, which runs:
;   ISCC.exe /DAppVersion=1.3.0 installer.iss
;
; The app was called QRCAD up to 1.1.0 and is CADFinder from 1.2.0. AppId is deliberately
; unchanged, so installing this over a QRCAD 1.0.0 / 1.1.0 install replaces it in place and
; renames its Add/Remove entry instead of leaving two.
;
; Unrelated: an older Electron "QRCAD 3D Retrieval System" 2.0.0 (by Venkata Gowtham Royal K)
; once owned %LOCALAPPDATA%\Programs\QRCAD; it was uninstalled on 2026-11-27 and its installer
; is still at qrcad_other\CADIM\test databse\QRCAD_Setup_v2.0.0.exe. The CADFinder names do not
; collide with it at all.

#define AppName       "CADFinder"
#define AppPublisher  "Parikalp Solutions Pvt Ltd"
#define AppURL        "https://parikalp.com"
#define AppExe        "CADFinder.exe"
#ifndef AppVersion
  #define AppVersion  "1.3.0"
#endif

[Setup]
; A fresh GUID: the old app's key is a UUIDv5 of "com.qrcad.app", so the two never collide.
AppId={{8E4C1F7A-2B93-4D56-A0E8-6F31C9D27B45}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
VersionInfoDescription=CADFinder CAD part search
VersionInfoVersion={#AppVersion}

; {autopf} = %LOCALAPPDATA%\Programs for a per-user install, C:\Program Files for all users.
DefaultDirName={autopf}\CADFinder
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
AllowNoIcons=yes
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}

; Default to the no-admin install and let the user pick; also enables /CURRENTUSER and /ALLUSERS.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline

; The payload is a 64-bit Nuitka build: refuse a 32-bit machine rather than install a broken copy.
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

OutputDir=.
OutputBaseFilename=CADFinder_Setup_{#AppVersion}
SetupIconFile=..\02_ui\static\icon.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
DisableWelcomePage=no
; ~400 MB of payload needs room to unpack
ExtraDiskSpaceRequired=0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; CADFinder\ is the Nuitka standalone output; recursesubdirs picks up static\, parts\ and the DLLs.
Source: "CADFinder\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
; Note: an earlier version read the program here to make Windows scan it behind the progress
; bar. Measured on 2026-11-27 it made no difference - the first launch still took 53 s, while
; later launches take 1.3 s - because Windows scans on execute, not on read. Removed: it only
; added seconds to the install. The real fix is a signed binary (see sign.ps1).
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; \
  Flags: nowait postinstall skipifsilent

; Databases, search history and logs live in %LOCALAPPDATA%\CADFinder and are intentionally left
; behind on uninstall; only the program folder is removed.
