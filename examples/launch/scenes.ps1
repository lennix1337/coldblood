# Renders the other films that play in the launch film. Each one is an example of this repository, built and rendered
# twice: with the old value and with the new value of the one line that changes. The values come from `edits` in
# takes.blood, the same rows that the code on the screen shows.
param(
    [Parameter(Mandatory)][string]$Nvrtc,
    [string]$Out = 'scenes'
)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path "$PSScriptRoot\..\.."
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path

& "$root\examples\tracked-phone\prepare.ps1" -Out "$Out\media" | Out-Null
$options = @{ 'blocks' = @(); 'tracked-phone' = @('--media', "$Out\media"); 'app-ad' = @('--shape', 'middle') }

$takes = [IO.File]::ReadAllText("$PSScriptRoot\takes.blood")
$edits = [regex]::Matches($takes, 'Edit \{ file: "([^"]+)".*?line: "([^"]+)", old: "([^"]+)", new: "([^"]+)"')
if ($edits.Count -ne $options.Count) { throw "Found $($edits.Count) edits in takes.blood for $($options.Count) films." }
foreach ($edit in $edits) {
    $example, $line, $old, $new = ($edit.Groups | Select-Object -Skip 1).Value
    $program = $example -replace '-', '_'
    $file = "$root\examples\$example\main.blood"
    $code = [IO.File]::ReadAllText($file)
    $row = [regex]('(?m)^' + [regex]::Escape($line) + '\S+')
    if ($row.Matches($code).Count -ne 1) { throw "The line '$line' is not in $example." }
    # The value is changed in place for each build, and the file is put back.
    try {
        foreach ($take in @(@('old', $old), @('new', $new))) {
            $name = "$example-$($take[0])"
            [IO.File]::WriteAllText($file, $row.Replace($code, $line + $take[1]))
            & "$root\build.ps1" -Package "$root\examples\$example" -Entry "$program.main" -Out "$Out\bin-$name"
            if ($LASTEXITCODE) { throw "Could not build $name." }
            # A finished shot does not know the value it was built with.
            & "$Out\bin-$name\$program.exe" --nvrtc $Nvrtc --kernels "$Out\bin-$name\kernels" --out "$Out\$name" --force @($options[$example])
            if ($LASTEXITCODE) { throw "Could not render $name." }
        }
    } finally { [IO.File]::WriteAllText($file, $code) }
}
