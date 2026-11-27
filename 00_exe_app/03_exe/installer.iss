; QRCAD installer (Inno Setup 6). Build with 03_exe\make_installer.ps1, which runs:
;   ISCC.exe /DAppVersion=1.0.0 installer.iss
;
; The older Electron "QRCAD 3D Retrieval System" 2.0.0 (by Venkata Gowtham Royal K) used to own
; %LOCALAPPDATA%\Programs\QRCAD and the desktop shortcut QRCAD.lnk; it was uninstalled on
; 2026-11-27, so the plain names are free. Its own installer is still at
; qrcad_other\CADIM\test databse\QRCAD_Setup_v2.0.0.exe if it ever has to come back - if it does,
; give this one distinct names again or the two will collide.

#define AppName       "QRCAD"
#define AppPublisher  "Parikalp Solutions Pvt Ltd"
#define AppURL        "https://parikalp.com"
#define AppExe        "QRCAD.exe"
#ifndef AppVersion
  #define AppVersion  "1.0.0"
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
VersionInfoDescription=QRCAD CAD part search
VersionInfoVersion={#AppVersion}

; {autopf} = %LOCALAPPDATA%\Programs for a per-user install, C:\Program Files for all users.
DefaultDirName={autopf}\QRCAD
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
OutputBaseFilename=QRCAD_Setup_{#AppVersion}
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
; QRCAD\ is the Nuitka standalone output; recursesubdirs picks up static\, parts\ and the DLLs.
Source: "QRCAD\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
; Read the program through once so the antivirus scans it here, behind the installer's own
; progress bar, instead of stalling the user's very first launch of a binary Windows has not
; seen before. Costs a few seconds during install; saves a bad first impression.
Filename: "{cmd}"; Parameters: "/c type ""{app}\{#AppExe}"" > nul";   StatusMsg: "Preparing {#AppName} for first launch..."; Flags: runhidden
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; \
  Flags: nowait postinstall skipifsilent

; Databases, search history and logs live in %LOCALAPPDATA%\QRCAD and are intentionally left
; behind on uninstall; only the program folder is removed.
