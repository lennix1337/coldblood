# Builds a Blood program that uses Coldblood and puts the CUDA kernels beside it.
#   ./build.ps1 -Package examples/lake -Entry lake.main -Out bin
# The compiler goes to ~\.cache\blood, pinned by version and checksum.
param(
    [string]$Package = "$PSScriptRoot\examples\lake",
    [string]$Entry = "",
    [string]$Out = "$PSScriptRoot\bin"
)
$ErrorActionPreference = 'Stop'
$version = '0.0.30'
$sum = 'cd2afe5aeeb4a63d72cf7800b27bb349a99b069ddbae7592852778dbf9fddbec'
$toolchain = Join-Path $env:USERPROFILE ".cache\blood\toolchain-$version"
$blood = "$toolchain\bin\blood.exe"
if (-not (Test-Path $blood)) {
    $fresh = "$toolchain.$PID"
    New-Item -ItemType Directory -Force $fresh | Out-Null
    try {
        curl.exe -fsSL -o "$fresh\blood.zip" "https://github.com/anomalyco/blood/releases/download/v$version/blood-$version-windows-x86_64.zip"
        if ($LASTEXITCODE) { throw 'Could not download Blood.' }
        if ((Get-FileHash "$fresh\blood.zip" -Algorithm SHA256).Hash -ne $sum) { throw 'The Blood archive does not match its checksum.' }
        Expand-Archive "$fresh\blood.zip" "$fresh\out"
        Move-Item (Get-ChildItem "$fresh\out" -Recurse -Filter blood.exe | Select-Object -First 1).Directory.Parent.FullName $toolchain
    } finally { Remove-Item -Recurse -Force $fresh }
}
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'The Visual C++ build tools are required.' }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>nul && set" | ForEach-Object {
    if ($_ -match '^(INCLUDE|LIB|LIBPATH|PATH)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
$clang = @("$vs\VC\Tools\Llvm\x64\bin", "$env:ProgramFiles\LLVM\bin") | Where-Object { Test-Path "$_\clang.exe" } | Select-Object -First 1
if (-not $clang) { throw 'Clang 16 or newer is required.' }
$env:PATH = "$clang;$env:PATH"
$env:BLOOD_TOOLCHAIN = 'local'

$Package = (Resolve-Path $Package).Path
if (-not $Entry) { $Entry = "$((Split-Path $Package -Leaf) -replace '-', '_').main" }
$name = $Entry.Split('.')[0]
New-Item -ItemType Directory -Force "$Out\kernels" | Out-Null
$Out = (Resolve-Path $Out).Path
Push-Location $Package
try { & $blood build $Entry -o "$Out\$name.exe"; if ($LASTEXITCODE) { throw 'Build failed.' } }
finally { Pop-Location }
Copy-Item "$PSScriptRoot\kernels\*.cu" "$Out\kernels\" -Force
"$Out\$name.exe"
