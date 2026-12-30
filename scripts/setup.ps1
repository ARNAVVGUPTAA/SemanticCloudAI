$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw 'Install Rust and the Visual Studio C++ build tools, then rerun this script.' }
cargo build --release --locked
if ($LASTEXITCODE -ne 0) { throw 'Rust build failed' }
& ./target/release/semantic-cloud.exe setup
if ($LASTEXITCODE -ne 0) { throw 'Setup failed. Read the dependency check above.' }
Write-Output 'Start .\target\release\semantic-cloud.exe and choose a folder.'
