# The Atlantic Crossing

A ten-second field atlas of the 1866 transatlantic cable. The existing planet dives into a tilted map, the cable advances from Valentia to Heart’s Content, and timed captions tell the story. The scene synthesizes its own atmospheric bed and signals. `world.geojson` is a rounded and property-reduced derivative of [Natural Earth 1:110m Admin 0 Countries, v5.1.2](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2/geojson), public domain. The derivative and subtitle fixtures are dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

From the repository root, using the same Windows tools as the lake example:

```powershell
.\build.ps1 -Package examples/map
.\bin\map.exe --nvrtc <path-to-nvrtc-dll> --out out/atlas
```

The render command writes `out/atlas/picture.mp4` with AAC sound and a selectable subtitle track, `picture.srt`, and `timings.csv`. The selectable subtitles are off by default because the example also burns highlighted subtitles. Use `--mercator` for Mercator instead of Lambert cylindrical equal-area, `--at 4,7` for stills, or `--voice voice.wav` to mix your own optional dry narration over the synthesised bed. Start it at the first cue if you change the timings in `main.blood`. Use `--assets` to run from another working directory and `--font` / `--display-font` to use other TrueType fonts.

The same executable has a 1.5 s sync example at 24 fps. Frame 13 is white and the click starts at sample 26000 before AAC encoding. Its SRT fixture includes Portuguese, German and French characters. `--silent` omits the sound track altogether.

```powershell
.\bin\map.exe --nvrtc <path-to-nvrtc-dll> --click --vertical --out out/sync
```

## Using the modules

- `Job.sound`: add `SoundTrack`s with `.Voice`, `.Music`, or `.Effect` roles. Clip start times are in the film, while gain and pan keys and fade durations are relative to the clip. Fades are equal-power; overlap their intervals to crossfade. Tracks have bass and treble controls and an optional WAV impulse response. PCM WAV files decode directly; other formats use ffmpeg. The master defaults to −14 LUFS with a −1 dBTP ceiling checked after AAC encoding. Below the loudness gate the limiter still applies; there is no meaningful integrated loudness target for silence or a very short event.
- `Subtitles.srt` and `Subtitles.words` load text. Word JSON is an array of cues, each with `words`: `[{"text":"Hello","start":0.25,"end":0.70}]`. Times are seconds on the film clock. Use `Engine.subtitles` to prepare the layer and put it in `Job.subtitles`; `SubtitleStyle` controls burning, the background plate, and optional embedding. Call `Engine.free_subtitles` after the render.
- `MapData.load` accepts a GeoJSON FeatureCollection of `Polygon` and `MultiPolygon` features, including holes. Split geometry at the antimeridian as in RFC 7946. Resolve `properties.ADM0_A3` or `properties.name` with `MapData.country`, then upload once with `Engine.atlas`. `MapView.fly` animates center, magnification and tilt. Animate `MapInk.amount` for individual areas and `Engine.map_route` progress for the path. Draw markers before `finish`; place collision-filtered labels after it. `MapView.from_globe` matches the local scale of a nadir planet camera so the existing globe and map can transition while the camera moves. Call `Engine.free_atlas` when done.
EOF