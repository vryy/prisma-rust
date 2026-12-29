# Windows (PowerShell) version of android-run.sh.
#
# Cross-compile an example for Android, push it to a USB-connected phone and
# run it there. Output prints in this terminal; result files stay on the phone
# in /data/local/tmp/prisma/output/<example> (fetch with `adb pull`).
#
# Needs: Android NDK ($env:ANDROID_NDK_HOME set), `cargo install cargo-ndk`,
# `rustup target add aarch64-linux-android`, adb (Android SDK platform-tools)
# on PATH, USB debugging enabled on the phone.
#
# Usage (from any folder):
#   powershell -ExecutionPolicy Bypass -File scripts\android-run.ps1 cantilever --gpu-solve
#   .\scripts\android-run.ps1 solver_bench --cells 80 8 8
#
# No param() block on purpose: arguments such as --gpu-solve must reach the
# example unchanged instead of being parsed as PowerShell parameters.

$ErrorActionPreference = 'Stop'

if ($args.Count -lt 1) {
    Write-Error 'usage: android-run.ps1 <example> [args...]'
    exit 2
}
$example = [string]$args[0]
$rest = @($args | Select-Object -Skip 1 | ForEach-Object { [string]$_ })

$abi = if ($env:ANDROID_ABI) { $env:ANDROID_ABI } else { 'arm64-v8a' }
$triple = if ($env:ANDROID_TRIPLE) { $env:ANDROID_TRIPLE } else { 'aarch64-linux-android' }
$dir = '/data/local/tmp/prisma'

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

foreach ($tool in 'cargo', 'adb') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool not found on PATH"
    }
}
if (-not $env:ANDROID_NDK_HOME) {
    Write-Warning 'ANDROID_NDK_HOME is not set; cargo-ndk will try to find the NDK itself.'
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    Invoke-Checked cargo @('ndk', '-t', $abi, 'build', '--release', '--example', $example)

    # Android binaries have no .exe suffix, even when built on Windows.
    $bin = Join-Path 'target' (Join-Path $triple (Join-Path 'release' (Join-Path 'examples' $example)))
    if (-not (Test-Path $bin)) { throw "built binary not found: $bin" }

    Invoke-Checked adb @('shell', 'mkdir', '-p', $dir)
    Invoke-Checked adb @('push', $bin, "$dir/") | Out-Null
    Invoke-Checked adb @('shell', 'chmod', '755', "$dir/$example")

    # Single-quote each argument for the phone's shell (' becomes '\'').
    $quoted = ($rest | ForEach-Object { "'" + ($_ -replace "'", "'\''") + "'" }) -join ' '
    Invoke-Checked adb @('shell', "cd $dir && ./$example $quoted")
}
finally {
    Pop-Location
}
