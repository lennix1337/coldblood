# Fetches the footage, pictures and the face model of the talking example into examples/talking/media,
# makes its sounds, and transcribes the take with faster-whisper (`-Python` names an interpreter that has it,
# `-Model` the Whisper model).
# Sources and licences: see README.md.
param([string]$Out = "$PSScriptRoot\media", [string]$Python = 'python', [string]$Model = 'small')
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Out | Out-Null
$commons = 'https://upload.wikimedia.org/wikipedia/commons'
$files = @{
    'face.onnx'    = 'https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx'
    'omar.webm'    = "$commons/f/f8/WIKITONGUES-_Omar_Speaking_English_and_Jamaican_Patois.webm"
    'puzzle.jpg'   = "$commons/6/61/Jigsaw_Puzzle_interchangeable_pieces.jpg"
    'kingston.jpg' = "$commons/c/c0/A._Duperly_%26_Sons_-_King_Street%2C_Kingston%2C_Jamaica_3006513438.jpg"
    'waves.webm'   = "$commons/2/29/Sunny_waves_at_Cattle_Point_%2840789227201%29.webm"
}
foreach ($name in $files.Keys) {
    $path = Join-Path $Out $name
    if (Test-Path $path) { continue }
    curl.exe -fsSL -A 'coldblood-example/1.0 (https://github.com/lennix1337/coldblood)' -o "$path.part" $files[$name]
    if ($LASTEXITCODE) { throw "Could not fetch $name." }
    Move-Item "$path.part" $path
}
# 34 seconds of the interview: the raw take, with a breath after the last sentence.
if (-not (Test-Path "$Out\take.mp4")) {
    ffmpeg -v error -y -ss 197.4 -t 34.4 -i "$Out\omar.webm" -c:v libx264 -crf 15 -preset fast -pix_fmt yuv420p -c:a aac -b:a 192k "$Out\take.mp4"
    if ($LASTEXITCODE) { throw 'Could not cut the take.' }
}
if (-not (Test-Path "$Out\take.json")) {
    & $Python "$PSScriptRoot\transcribe.py" "$Out\take.mp4" "$Out\take.json" $Model
    if ($LASTEXITCODE) { throw 'Could not transcribe the take.' }
}
# Sounds made here, so nothing needs a licence: a pop, a whoosh and a soft bed.
ffmpeg -v error -y -f lavfi -i 'aevalsrc=0.6*sin(2*PI*(520+900*exp(-40*t))*t)*exp(-28*t):s=48000:d=0.2' "$Out\pop.wav"
ffmpeg -v error -y -f lavfi -i 'anoisesrc=color=pink:r=48000:d=0.55:a=0.6:seed=3' -af 'bandpass=f=1300:w=1500,afade=t=in:d=0.3:curve=qsin,afade=t=out:st=0.3:d=0.25' "$Out\whoosh.wav"
$chords = 'aevalsrc=0.16*(sin(2*PI*220*t)+sin(2*PI*277.18*t)*(lt(mod(t\,8)\,4))+sin(2*PI*261.63*t)*(gte(mod(t\,8)\,4))+sin(2*PI*329.63*t)*0.7)*(0.75+0.25*exp(-6*mod(t\,0.5))):s=48000:d=16'
ffmpeg -v error -y -f lavfi -i $chords -af 'lowpass=f=1600,aecho=0.8:0.7:90:0.25' "$Out\bed.wav"
if ($LASTEXITCODE) { throw 'Could not make the sounds.' }
