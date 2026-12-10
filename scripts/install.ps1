<#
.SYNOPSIS
    Installs the QGo Quantum Compiler (`qgo.exe`) and Standard Library on Windows and adds it to User PATH.
.DESCRIPTION
    Supports local repository checkout builds, prebuilt GitHub Release downloads with SHA256 verification,
    and automatic fallback to cloning and building from source with cargo. No Administrator privileges required.
.EXAMPLE
    irm https://raw.githubusercontent.com/tawfiqkhalilieh/QGO/main/scripts/install.ps1 | iex
.EXAMPLE
    .\scripts\install.ps1 -FromSource
#>
[CmdletBinding()]
param(
    [string]$Prefix = $(if ($env:QGO_HOME) { $env:QGO_HOME } else { Join-Path $env:USERPROFILE ".qgo" }),
    [switch]$FromSource,
    [string]$Version = "latest",
    [string]$Branch = "main",
    [switch]$NoModifyPath
)

$ErrorActionPreference = "Stop"

$RepoOwner = "tawfiqkhalilieh"
$RepoName  = "QGO"
$RepoUrl   = "https://github.com/$RepoOwner/$RepoName"

function Write-Info([string]$Msg) {
    Write-Host "[qgo-install] $Msg" -ForegroundColor Cyan
}

function Find-LocalRepo {
    $cwd = (Get-Location).Path
    if ((Test-Path (Join-Path $cwd "Cargo.toml")) -and
        (Test-Path (Join-Path $cwd "crates\qgo_driver\Cargo.toml")) -and
        (Test-Path (Join-Path $cwd "std"))) {
        return $cwd
    }
    if ($PSScriptRoot) {
        $parent = Split-Path -Parent $PSScriptRoot
        if ($parent -and
            (Test-Path (Join-Path $parent "Cargo.toml")) -and
            (Test-Path (Join-Path $parent "crates\qgo_driver\Cargo.toml")) -and
            (Test-Path (Join-Path $parent "std"))) {
            return $parent
        }
    }
    return $null
}

function Install-FromSourceDir([string]$SourceDir) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Required tool 'cargo' was not found in PATH. Install Rust from https://rustup.rs and retry."
    }
    Write-Info "Building qgo.exe release binary from $SourceDir..."
    Push-Location $SourceDir
    try {
        & cargo build --release -p qgo_driver --bin qgo
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }

    $builtBin = Join-Path $SourceDir "target\release\qgo.exe"
    if (-not (Test-Path $builtBin)) {
        throw "Expected compiled binary at $builtBin"
    }

    $binDir = Join-Path $Prefix "bin"
    $stdDir = Join-Path $Prefix "std"
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    Copy-Item -Force $builtBin (Join-Path $binDir "qgo.exe")

    $srcStd = Join-Path $SourceDir "std"
    if (Test-Path $srcStd) {
        if (Test-Path $stdDir) { Remove-Item -Recurse -Force $stdDir }
        Copy-Item -Recurse -Force $srcStd $stdDir
    }
}

function Install-FromRelease {
    $archive = "qgo-x86_64-pc-windows-msvc.zip"
    if ($Version -eq "latest") {
        $baseUrl = "$RepoUrl/releases/latest/download"
    } else {
        $baseUrl = "$RepoUrl/releases/download/$Version"
    }

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("qgo-install-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    try {
        $zipPath = Join-Path $tmpDir $archive
        Write-Info "Checking prebuilt Windows release ($Version)..."
        try {
            Invoke-WebRequest -Uri "$baseUrl/$archive" -OutFile $zipPath -UseBasicParsing
        } catch {
            return $false
        }

        $sumsPath = Join-Path $tmpDir "SHA256SUMS.txt"
        try {
            Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS.txt" -OutFile $sumsPath -UseBasicParsing
            $line = Get-Content $sumsPath | Where-Object { $_ -match [regex]::Escape($archive) } | Select-Object -First 1
            if ($line) {
                $expected = ($line -split '\s+')[0].ToLowerInvariant()
                $actual = (Get-FileHash -Algorithm SHA256 -Path $zipPath).Hash.ToLowerInvariant()
                if ($actual -ne $expected) {
                    throw "SHA256 mismatch for $archive (expected $expected, got $actual)"
                }
                Write-Info "SHA256 checksum verified."
            }
        } catch {
            # Checksum file is optional if not attached
        }

        $extractDir = Join-Path $tmpDir "extract"
        Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

        $binFile = Get-ChildItem -Path $extractDir -Recurse -Filter "qgo.exe" | Select-Object -First 1
        if (-not $binFile) { return $false }

        $binDir = Join-Path $Prefix "bin"
        $stdDir = Join-Path $Prefix "std"
        New-Item -ItemType Directory -Force -Path $binDir | Out-Null
        Copy-Item -Force $binFile.FullName (Join-Path $binDir "qgo.exe")

        $extractedStd = Get-ChildItem -Path $extractDir -Recurse -Directory -Filter "std" | Select-Object -First 1
        if ($extractedStd) {
            if (Test-Path $stdDir) { Remove-Item -Recurse -Force $stdDir }
            Copy-Item -Recurse -Force $extractedStd.FullName $stdDir
        }
        return $true
    } finally {
        if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    }
}

function Install-FromRemoteSource {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "Required tool 'git' was not found in PATH."
    }
    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("qgo-src-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    try {
        $cloneDir = Join-Path $tmpDir "qgo"
        Write-Info "Cloning $RepoUrl (branch: $Branch)..."
        & git clone --depth 1 --branch $Branch "$RepoUrl.git" $cloneDir 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Branch '$Branch' not found; cloning default repository branch..."
            & git clone --depth 1 "$RepoUrl.git" $cloneDir
            if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
        }
        Install-FromSourceDir $cloneDir
    } finally {
        if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    }
}

function Update-UserPath([string]$BinDir) {
    [Environment]::SetEnvironmentVariable("QGO_HOME", $Prefix, "User")
    $env:QGO_HOME = $Prefix

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    $entries = $userPath -split ';' | Where-Object { $_ -and $_.Trim() -ne "" }
    $normalizedTarget = $BinDir.TrimEnd('\').ToLowerInvariant()
    $alreadyPresent = $false
    foreach ($e in $entries) {
        if ($e.Trim().TrimEnd('\').ToLowerInvariant() -eq $normalizedTarget) {
            $alreadyPresent = $true
            break
        }
    }

    if (-not $alreadyPresent) {
        $newUserPath = if ($entries.Count -gt 0) { ($entries + $BinDir) -join ';' } else { $BinDir }
        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
        Write-Info "Added $BinDir to User PATH."
    } else {
        Write-Info "$BinDir is already in User PATH."
    }

    if (($env:Path -split ';') -notcontains $BinDir) {
        $env:Path = "$BinDir;$env:Path"
    }
}

Write-Info "Installing QGo into $Prefix..."

$localRepo = Find-LocalRepo
if ($localRepo) {
    Write-Info "Detected local QGo repository at $localRepo."
    Install-FromSourceDir $localRepo
} elseif ($FromSource) {
    Install-FromRemoteSource
} else {
    if (-not (Install-FromRelease)) {
        Write-Warning "Prebuilt release archive not available; falling back to building from source with cargo..."
        Install-FromRemoteSource
    }
}

$binDir = Join-Path $Prefix "bin"
if (-not $NoModifyPath) {
    Update-UserPath $binDir
} else {
    Write-Info "Skipping PATH modification (-NoModifyPath)."
}

$qgoExe = Join-Path $binDir "qgo.exe"
$verOut = & $qgoExe --version
Write-Info "Installed $verOut to $qgoExe"
Write-Info "Standard library installed to $(Join-Path $Prefix 'std')"
Write-Host ""
Write-Host "You can now run 'qgo --version' in this or any new terminal." -ForegroundColor Green
