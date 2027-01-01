# Renders the other films that play in the launch film. Each one is an example of this repository, built as it is;
# the ad is built twice, the second time with the one value that changes in the film.
param(
    [Parameter(Mandatory)][string]$Nvrtc,
    [Parameter(Mandatory)][string]$Accent,
    [string]$Out = 'scenes'
)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path "$PSScriptRoot\..\.."
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path

function Render($example, $name, $options) {
    & "$root\build.ps1" -Package "$root\examples\$example" -Entry "$($example -replace '-', '_').main" -Out "$Out\bin-$name"
    if ($LASTEXITCODE) { throw "Could not build $example." }
    & "$Out\bin-$name\$($example -replace '-', '_').exe" --nvrtc $Nvrtc --kernels "$Out\bin-$name\kernels" --out "$Out\$name" @options
    if ($LASTEXITCODE) { throw "Could not render $example." }
}

& "$root\examples\tracked-phone\prepare.ps1" -Out "$Out\media" | Out-Null
Render blocks blocks @()
Render tracked-phone phone @('--media', "$Out\media")
Render app-ad ad @('--shape', 'middle')

# The accent, changed in place for one build and put back.
$file = "$root\examples\app-ad\main.blood"
$code = [IO.File]::ReadAllText($file)
$line = 'const VIOLET: u32 = 0x6C4CF1'
if (-not $code.Contains($line)) { throw 'The accent of the ad is not where it was.' }
try {
    [IO.File]::WriteAllText($file, $code.Replace($line, "const VIOLET: u32 = $Accent"))
    Render app-ad ad-accent @('--shape', 'middle')
} finally { [IO.File]::WriteAllText($file, $code) }
