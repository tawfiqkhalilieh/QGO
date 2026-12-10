<#
.SYNOPSIS
    Uninstalls the QGo Quantum Compiler and removes its User PATH entry on Windows.
#>
[CmdletBinding()]
param(
    [string]$Prefix = $(if ($env:QGO_HOME) { $env:QGO_HOME } else { Join-Path $env:USERPROFILE ".qgo" })
)

$ErrorActionPreference = "Stop"

$binDir = Join-Path $Prefix "bin"
$normalizedTarget = $binDir.TrimEnd('\').ToLowerInvariant()

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
    $filtered = $userPath -split ';' | Where-Object {
        $_ -and $_.Trim() -ne "" -and $_.Trim().TrimEnd('\').ToLowerInvariant() -ne $normalizedTarget
    }
    [Environment]::SetEnvironmentVariable("Path", ($filtered -join ';'), "User")
    Write-Host "[qgo-uninstall] Removed $binDir from User PATH." -ForegroundColor Cyan
}

[Environment]::SetEnvironmentVariable("QGO_HOME", $null, "User")

if (Test-Path $Prefix) {
    Remove-Item -Recurse -Force $Prefix
    Write-Host "[qgo-uninstall] Removed $Prefix." -ForegroundColor Cyan
} else {
    Write-Host "[qgo-uninstall] Install directory $Prefix was not found." -ForegroundColor Yellow
}

Write-Host "[qgo-uninstall] QGo has been uninstalled. Open a new terminal to refresh PATH." -ForegroundColor Green
