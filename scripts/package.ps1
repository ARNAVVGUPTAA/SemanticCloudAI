param([string]$ModelDirectory = 'model')
$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
Set-Location $project
$destination = Join-Path $project 'dist/semantic-cloud'
if (Test-Path $destination) { throw "Package directory already exists. Move it aside before packaging again: $destination" }
$exe = if ($env:OS -eq 'Windows_NT') { 'semantic-cloud.exe' } else { 'semantic-cloud' }
if (-not (Test-Path "target/release/$exe")) { throw 'Run cargo build --release first.' }
foreach ($asset in @('model.onnx','tokenizer.json')) {
    if (-not (Test-Path (Join-Path $ModelDirectory $asset))) { throw "Missing model asset $asset" }
}
New-Item -ItemType Directory -Force "$destination/model" | Out-Null
Copy-Item "target/release/$exe" $destination
Get-ChildItem 'target/release' -File | Where-Object { $_.Name -match 'onnxruntime.*(\.dll|\.dylib|\.so.*)$' } | ForEach-Object {
    [IO.File]::WriteAllBytes((Join-Path $destination $_.Name), [IO.File]::ReadAllBytes($_.FullName))
}
Copy-Item (Join-Path $ModelDirectory 'model.onnx') "$destination/model/"
Copy-Item (Join-Path $ModelDirectory 'tokenizer.json') "$destination/model/"
Copy-Item RUST.md "$destination/README.md"
Write-Output "Package prepared at $destination. Poppler and Tesseract must be installed on the destination computer."

if ($env:OS -eq 'Windows_NT') {
    Compress-Archive -Path $destination -DestinationPath (Join-Path $project 'dist/semantic-cloud.zip')
} else {
    tar -czf (Join-Path $project 'dist/semantic-cloud.tar.gz') -C (Join-Path $project 'dist') semantic-cloud
    if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed' }
}
