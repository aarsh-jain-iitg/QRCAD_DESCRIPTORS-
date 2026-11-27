; QRCAD installer (Inno Setup 6). Build with 03_exe\make_installer.ps1, which runs:
;   ISCC.exe /DAppVersion=1.0.0 installer.iss
;
; Names are deliberately distinct from the older Electron "QRCAD 3D Retrieval System" 2.0.0
; (by Venkata Gowtham Royal K), which is installed per-user and owns %LOCALAPPDATA%\Programs\QRCAD
; and the desktop shortcut QRCAD.lnk. Installing as plain "QRCAD" would land inside that app's
; folder and replace its shortcut, so this one lives under Parikalp\ and carries its own name.

#define AppName       "QRCAD Parikalp"
#define AppPublisher  "Parikalp"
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
; The Parikalp\ level is what keeps this out of the old app's folder.
DefaultDirName={autopf}\Parikalp\QRCAD
DefaultGroupName={#AppPublisher}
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
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; \
  Flags: nowait postinstall skipifsilent

; Databases, search history and logs live in %LOCALAPPDATA%\QRCAD and are intentionally left
; behind on uninstall; only the program folder is removed.
