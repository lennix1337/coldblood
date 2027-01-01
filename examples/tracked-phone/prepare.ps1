# Downloads the footage of the example. It is not part of the repository.
#   "Hand Holding Phone" by Mger Akopian, https://www.pexels.com/video/hand-holding-phone-12280159/
#   Pexels License, https://www.pexels.com/license/ : free to use and modify, credit not required. The video
#   must not be sold or redistributed on its own, so only this script is distributed.
param([string]$Out = 'out/tracked-phone-media')
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Out | Out-Null
$file = Join-Path $Out 'hand.mp4'
if (-not (Test-Path $file)) {
    curl.exe -fsSL -A 'Mozilla/5.0' -o "$file.part" 'https://www.pexels.com/download/video/12280159/'
    if ($LASTEXITCODE) { throw 'Could not download the footage.' }
    Move-Item "$file.part" $file
}
$file
