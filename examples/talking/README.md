# Talking to camera

One command turns a raw take of a person talking into a finished video: hesitations, restarts, repeated
words and long pauses are cut, the voice is cleaned, the face is framed for the shape asked for, the words
are captioned as they are said, and pictures or screens are shown on the words you choose.

From the repository root, with the tools of the other examples plus `onnxruntime.dll` (ONNX Runtime 1.17
or newer) and a Python with `faster-whisper` for the transcript:

```powershell
.\examples\talking\prepare.ps1 -Python <python-with-faster-whisper>   # footage, face model, transcript
.\build.ps1 -Package examples/talking
.\bin\talking.exe --take examples\talking\media\take.mp4 --words examples\talking\media\take.json `
    --cues examples\talking\cues.txt --model examples\talking\media\face.onnx `
    --ort <path-to-onnxruntime.dll> --nvrtc <path-to-nvrtc-dll> --out out/talking
.\bin\talking.exe --cues examples\talking\cues.txt --model examples\talking\media\face.onnx `
    --ort <...> --nvrtc <...> --out out/talking --shape 16:9
```

The film is `out/talking/9x16/picture.mp4` (and `16x9/`), with `timings.csv` beside it.

## Words

Any Whisper-like tool works: the cutter reads a JSON list of `{"word", "start", "end"}`, plain or inside
`words` or `segments[].words`. The included script runs faster-whisper:

```powershell
python examples\talking\transcribe.py take.mp4 take.json small.en
```

## The cut file

The first run writes `out/talking/cut.txt`; later runs follow it, so edit it and run again (`--recut`
decides anew):

```
take media\take.mp4 words=media\take.json
keep 0.120 3.480 | before is like a piece of the puzzle
drop 3.480 3.900 | like like | restart
keep 3.900 7.250 early=0.4 | when I say it to the person
```

The film plays the `keep` lines in order; move them to change the story. `early` starts a line's sound
before its picture, `late` lets it run past. Several recordings make one film: pass `--take` and `--words`
again; their loudness and colour are matched to the first. `--script lines.txt` keeps the last complete try
of each written line, in the order of the script. `--mic voice.wav` after a `--take` uses a separate
microphone, lined up by its sound.

## Cues

`--cues` says what happens on which word (`word` or `word:2` for its second time; the closing word of a
`show` is the first one said from its opening word on):

| Line | Effect |
|---|---|
| `punch word` | a short push in on the face |
| `show path full from to` | cut away to a picture or clip while the voice goes on |
| `show path circle from to` | the person springs into a circle over it |
| `show path split from to` | the person and it share the frame |
| `sound path word [db=x]` | an effect on that word |
| `music path [db=x]` | a looped bed, ducked under the voice |

`show` also takes `at=seconds` (where in the clip to begin), `speed=0.5`, `ramp=1.7:0.5` (speed eases
from one to the other), `phone` (grain, hand-held drift, breathing exposure) and `sync` (a screen recording
of the take itself, lined up by its sound). Relative paths start at the cue file's folder.

`--captions` picks `outline` (default), `box`, `clean` or `karaoke`. `--shape` picks `9:16` (default),
`16:9` or `1:1`. A 9:16 frame is always filled, cutting the sides of the take as much as needed;
`--band` shows a take too close for that as a band over a blurred copy.

The film ends a short breath after its last word, when the take goes on, and the sound goes down over it.

## Sources

- Take: 34 s of [WIKITONGUES – Omar speaking English and Jamaican Patois](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Omar_Speaking_English_and_Jamaican_Patois.webm),
  Wikitongues, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Cut, reframed and captioned here.
- Pictures: [jigsaw puzzle](https://commons.wikimedia.org/wiki/File:Jigsaw_Puzzle_interchangeable_pieces.jpg) (CC0),
  [King Street, Kingston](https://commons.wikimedia.org/wiki/File:A._Duperly_%26_Sons_-_King_Street,_Kingston,_Jamaica_3006513438.jpg)
  (A. Duperly & Sons, public domain),
  [waves at Cattle Point](https://commons.wikimedia.org/wiki/File:Sunny_waves_at_Cattle_Point_(40789227201).webm) (public domain).
- Face detector: [UltraFace RFB-320](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB), MIT.
- Sounds: synthesised by `prepare.ps1`.
