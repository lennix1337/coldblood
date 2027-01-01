# Keep fetched and generated source video outside Git. NASA footage is public domain; see README.md.
param([string]$Out = 'out/compositing-media', [string]$Aurora = '')
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Out | Out-Null
if (-not $Aurora) {
    $Aurora = Join-Path $Out 'aurora.ogv'
    if (-not (Test-Path $Aurora)) {
        curl.exe -fL -A 'Coldblood compositing example (NASA public domain)' -o "$Aurora.part" 'https://upload.wikimedia.org/wikipedia/commons/8/87/Aurora_Borealis_and_the_United_States_at_Night.ogv'
        if ($LASTEXITCODE) { throw 'NASA footage could not be fetched.' }
        Move-Item "$Aurora.part" $Aurora
    }
} else {
    Copy-Item $Aurora (Join-Path $Out 'aurora.ogv')
}
# This second copy exercises hardware decoding as well as the original 12 fps software-decoded footage.
ffmpeg -v error -y -i $Aurora -map 0:v:0 -an -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p `
    -colorspace smpte170m -color_trc bt709 -color_primaries smpte170m -color_range tv "$Out/night.mp4"
if ($LASTEXITCODE) { throw 'Could not build the H.264 source copy.' }
# An original target reticle, animated over a real solid-green backing; no alpha is baked in.
$filter = "geq=r='if(gt(abs(sqrt((X-W/2)^2+(Y-H/2)^2)-72-mod(T*27,65)),1.2),0,163)':g='if(gt(abs(sqrt((X-W/2)^2+(Y-H/2)^2)-72-mod(T*27,65)),1.2),255,249)':b='if(gt(abs(sqrt((X-W/2)^2+(Y-H/2)^2)-72-mod(T*27,65)),1.2),0,255)'"
ffmpeg -v error -y -f lavfi -i 'color=c=green:s=384x384:r=25:d=10' -an -vf "format=gbrp,$filter" `
    -c:v libx264 -preset fast -crf 14 -pix_fmt yuv444p -colorspace bt709 -color_range tv "$Out/signal.mp4"
if ($LASTEXITCODE) { throw 'Could not make the keyed source.' }
