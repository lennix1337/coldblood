# Cold Orbit

A silent 10-second trailer about an orbital night pass. The three shots use two overlapping cuts:
a whip and a dissolve. The reticle is an alpha PNG; the animated cyan pulse is an independent
video keyed from green and confined by an elliptical track matte. The film uses a 3D LUT and
2.39:1 letterboxing. No part of the soundtrack from the source is used.

From the repository root in PowerShell, with FFmpeg and FFprobe on `PATH`:

```powershell
./examples/compositing/prepare.ps1
./build.ps1 -Package examples/compositing
./bin/compositing.exe --out out/cold-orbit --nvrtc <path-to-nvrtc64_120_0.dll>
```

Output: `out/cold-orbit/picture.mp4`. Set `--codec hevc` for 10-bit HEVC or `--codec prores` for
ProRes 422 HQ (`picture.mov`). Separate output directories are convenient when comparing codecs.
Use `--at 2.0,4.6,8.9` for stills, or run the same command again to resume at the first unfinished
shot. `--media` overrides the directory with the source clips; `--assets` overrides this directory.

NASA Expedition 29 crew, [Aurora Borealis and the United States at Night](https://commons.wikimedia.org/wiki/File:Aurora_Borealis_and_the_United_States_at_Night.ogv),
2011, public domain. The preparation script copies or downloads the silent Theora original and makes
an H.264 derivative to exercise hardware decoding. `orbit.png`, `night.cube` and the generated pulse are original
assets released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

## Building another film

- `Engine.clip` opens a source, and `Engine.clip_frame` resolves it at absolute film time. Set
  `ClipTime` for a start, trim, speed, freeze, or last-frame hold. Close every clip with
  `defer engine.close_clip(move clip)?`. Video uses FFmpeg's best available decoder and streams
  through RAM; backward seeks replay from the trim point to keep resumed renders frame-exact.
- `Engine.layer` takes a clip frame, alpha picture, TrueType label, captured canvas or plain colour.
  Set `Transform` in output pixels and use `between` with your easing curve. A `Layer` defines its
  blend, crop, feather, key and optional matte. A positive `view_depth` tests it against the most
  recent landscape, globe or solids rendered into the canvas.
- For a transition, draw the outgoing shot, capture it, draw the incoming shot and call
  `Engine.transition`. Both shots use the same absolute film clock during the overlap. GPU resources
  can be reused across frames and released through the matching `free_*` functions.
- `ColourGrade` works on each layer or on the film. `.cube` tables receive display Rec.709 RGB,
  with trilinear sampling and input domain support. The compositor delivers SDR Rec.709;
  common PQ and HLG inputs are mapped into that range. Call `finish_composite` after all layers to
  preserve precision through HEVC and ProRes export.
