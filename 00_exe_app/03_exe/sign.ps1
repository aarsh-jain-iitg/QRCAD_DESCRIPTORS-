# Sign CADFinder.exe, if a certificate is configured. Called by build.ps1; safe to run on its own.
#
#   $env:CADFINDER_SIGN_PFX = "C:\path\cert.pfx"; $env:CADFINDER_SIGN_PASS = "..."   # file certificate
#   $env:CADFINDER_SIGN_THUMBPRINT = "A1B2..."                                   # cert already in the store
#                                                                            # (use this for a hardware token)
# With neither set, the build is simply left unsigned and says so.
#
# What signing changes:
#   unsigned          -> "Unknown publisher", SmartScreen warns on every machine
#   self-signed       -> your name shows IF the certificate is trusted on that PC (see -SelfSigned)
#   OV certificate    -> your name shows everywhere; SmartScreen warns until the app builds reputation
#   EV certificate    -> your name shows everywhere; SmartScreen trusts it immediately

param(
  [Parameter(Mandatory = $true)][string]$Path,
  [switch]$SelfSigned,                                  # make + use a test certificate (internal PCs only)
  [string]$TimestampUrl = "http://timestamp.digicert.com"
)
$ErrorActionPreference = "Stop"

$signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin" -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '\\x64\\' } | Sort-Object FullName | Select-Object -Last 1
if (-not $signtool) { Write-Host "NOT SIGNED: signtool.exe not found (install the Windows SDK)"; return }

if ($SelfSigned -and -not $env:CADFINDER_SIGN_THUMBPRINT -and -not $env:CADFINDER_SIGN_PFX) {
  $existing = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Where-Object { $_.Subject -eq "CN=Parikalp" -and $_.NotAfter -gt (Get-Date) } | Select-Object -First 1
  if (-not $existing) {
    $existing = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=Parikalp" `
                  -CertStoreLocation Cert:\CurrentUser\My -NotAfter (Get-Date).AddYears(3)
    Write-Host "Created self-signed certificate $($existing.Thumbprint)"
  }
  $env:CADFINDER_SIGN_THUMBPRINT = $existing.Thumbprint
  Export-Certificate -Cert $existing -FilePath (Join-Path (Split-Path -Parent $Path) "..\Parikalp-code-signing.cer") | Out-Null
  Write-Host "Exported Parikalp-code-signing.cer: install it under Trusted Root on each PC for the name to show"
}

if ($env:CADFINDER_SIGN_THUMBPRINT)  { $args = @("/sha1", $env:CADFINDER_SIGN_THUMBPRINT) }
elseif ($env:CADFINDER_SIGN_PFX)     { $args = @("/f", $env:CADFINDER_SIGN_PFX) + $(if ($env:CADFINDER_SIGN_PASS) { @("/p", $env:CADFINDER_SIGN_PASS) } else { @() }) }
else { Write-Host "NOT SIGNED: set CADFINDER_SIGN_PFX or CADFINDER_SIGN_THUMBPRINT (or pass -SelfSigned)"; return }

& $signtool.FullName sign @args /fd SHA256 /tr $TimestampUrl /td SHA256 /d "CADFinder" $Path
if ($LASTEXITCODE -ne 0) { throw "signtool failed ($LASTEXITCODE)" }
$sig = Get-AuthenticodeSignature $Path
Write-Host "Signed $Path"
Write-Host "  signer      : $($sig.SignerCertificate.Subject)"
Write-Host "  timestamped : $([bool]$sig.TimeStamperCertificate)"
if ($sig.Status -ne "Valid") {
  Write-Host "  trust       : $($sig.Status) - expected for a self-signed certificate until"
  Write-Host "                Parikalp-code-signing.cer is installed under Trusted Root on the PC."
} else {
  Write-Host "  trust       : Valid"
}
