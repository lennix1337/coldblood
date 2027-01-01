# Coldblood

A GPU video renderer written in [Blood](https://github.com/anomalyco/blood). A scene is a small Blood
program: it sets a camera and a look for each frame, and Coldblood draws it on an NVIDIA card and
writes H.264.

**It replaces a Python and PyTorch renderer.** The old one made the frames of a documentary, but PyTorch
kept the memory of past frames: on a 12 GB card, one long render spilled over and held 24 GB of system
memory. Coldblood draws the same shot with no Python and no PyTorch, and the [frames match](#compare).

[![Watch the 29-second film: Coldblood against the Python renderer](compare/film.jpg)](https://github.com/lennix1337/coldblood/releases/download/film/coldblood-film.mp4)

## Speed

The 105 second documentary (3149 frames, 1920x1080, 30 fps, 19 shots), drawn by both renderers on an
RTX 4070 SUPER with the same NVENC settings:

| | Python and PyTorch | Coldblood |
|---|---|---|
| Draw and encode all frames | 1 h 56 min | 25 s |
| With start-up, one run per shot | 1 h 59 min | 2 min 35 s |
| Highest card memory in use | 10.7 GiB | 2.6 GiB |
| Highest process memory | 2.9 GiB | 0.36 GiB |

Coldblood renders the whole film in one run in 35 s, start-up included (3.0 GiB of card memory).

| Kind of shot | Frames | Python, ms per frame | Coldblood, ms per frame | Times faster |
|---|---|---|---|---|
| Landscape with solids (people, cabins) | 1187 | 5559 | 13.3 | 418 |
| Landscape with water or ice | 252 | 993 | 6.3 | 158 |
| Still pictures | 645 | 62 | 4.1 | 15 |
| Planet | 1065 | 65 | 4.4 | 15 |

The smallest gain of any shot is 11 times per frame. Start-up is the other cost: a run takes 5 to 9 s
before and after its frames, so a short single shot gains much less than the table suggests. One shot of
118 frames takes 125 s with Python and 6.2 s with Coldblood, of which 0.75 s are frames.

How it was measured: one process per shot, Python then Coldblood, the same frames, Coldblood with
`--only <shot> --force`. One shot ran three times for each renderer; the others ran once. Card memory is
the whole card as the CUDA driver reports it after each frame, so it includes about 0.75 GiB used by
the desktop. Every frame of every run is in [`compare/frames.csv`](compare/frames.csv).

This is a first version. The list of what is missing is below.

![Four frames of the lake example](examples/lake/frames.jpg)

## What runs

- **Landscape:** height fields (a detailed one near, a coarse one far), stamped trees and box houses,
  sky and clouds, sun shadows, water with waves and reflections, height fog. The scene chooses the
  colours of ground, rock and foliage, and can lay snow.
- **Solids:** signed-distance figures, cabins, crosses and lanterns, lit like the landscape, with footprints and
  shadows on the ground.
- **Particles:** chimney smoke, falling snow, drifting wind ribbons, stars, dots that pulse on a place.
- **Planet:** a globe from your own equirectangular pictures (day, night, relief), lines along parallels, a
  current, a graticule, and a piece of it raised into 3D relief.
- **Pictures:** still images as flat sheets that a camera flies over, in 3D, with depth of field. Very large
  JPEGs are decoded at a fraction of their size.
- **Finish:** bloom, filmic curve, colour grade, vignette, grain, fade.
- **Text:** TrueType labels with a soft shadow, plates behind text and flat rules.
- **Timeline:** named shots, one video file per shot, joined at the end. A render that stops resumes
  at the first unfinished shot. Single frames can be saved as PNG.
- **Output:** any frame size and frame rate per scene; H.264 by NVENC in bt709.

The example uses the landscape, smoke, finish, text and timeline. The other parts draw a 105 second
documentary that is not in this repository; they have no example yet.

## Not there yet

Video input, compositing of layers over filmed clips, subtitles, animated maps, loading 3D models
(the solids are built in code), audio. Linux, macOS and non-NVIDIA cards are not supported.

## Build

You need Windows x64 and an NVIDIA GPU with a recent driver (tested: RTX 4070 SUPER, driver 621.24), and:

- Visual Studio 2022 Build Tools with "Desktop development with C++" and "C++ Clang tools";
- Git (the first build fetches one Blood package);
- [ffmpeg](https://ffmpeg.org/download.html) with `h264_nvenc`, on `PATH`;
- NVRTC 12, NVIDIA's runtime compiler. A CUDA Toolkit 12 install has it. Without the toolkit, take it
  from NVIDIA's package:

```powershell
curl.exe -L -o nvrtc.whl https://files.pythonhosted.org/packages/7c/30/8c844bfb770f045bcd8b2c83455c5afb45983e1a8abf0c4e5297b481b6a5/nvidia_cuda_nvrtc_cu12-12.4.127-py3-none-win_amd64.whl
mkdir nvrtc
tar -xf nvrtc.whl -C nvrtc
```

Then build the example:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

You do not install Blood. `build.ps1` downloads the compiler version it pins into
`%USERPROFILE%\.cache\blood` and checks its SHA-256.

## Run

```powershell
.\bin\lake.exe --nvrtc nvrtc\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll
```

The video is `out\picture.mp4`: eight seconds at 1080x1920. It needs no data files; the ground is
generated from noise. With a CUDA Toolkit on `PATH`, `--nvrtc` is not needed.

| Option | Effect |
|---|---|
| `--at 1,5.5` | save the frames at these seconds to `out\stills\` |
| `--only arrive` | render these shots and do not join |
| `--force` | render finished shots again (a finished shot is skipped even if the code changed) |
| `--out DIR` | output folder, `out` by default |
| `--ffmpeg PATH`, `--kernels DIR` | where ffmpeg and the `.cu` files are |
| `--font FILE` | TrueType font of the example's text, Georgia by default |

Each render writes `out\timings.csv`: time per frame, video memory in use and peak process memory.

## Write a scene

Copy `examples/lake` to `examples/yours`, rename the package, and build it with
`build.ps1 -Package examples/yours`. The engine is not edited. A scene:

1. builds its `Grid`s (heights in metres above the water) and stamps trees and houses on them;
2. opens an `Engine` with its frame size and uploads the grids with `engine.landscape`;
3. calls `coldblood.render` with a list of `Shot`s and a function that draws one frame:
   `draw_landscape`, `finish`, then `stamp` for text.

[`examples/lake/main.blood`](examples/lake/main.blood) does all of this in one file.

## What is Blood and what is CUDA C

- **CUDA C** (`kernels/`): everything that runs per pixel or per particle on the GPU: ray march,
  shading, sky, water, fog, solids, planet, relief, pictures, particle splats, bloom, grade and text
  compositing. NVRTC compiles it when the program starts.
- **Blood** (`engine/`, `examples/`): everything else: loading CUDA and NVRTC, GPU memory, camera,
  grids, particle motion, text rasterizing, data and picture readers, timeline, resume and the encoder.

## Compare

`compare/` holds three frames of one shot from the renderer this replaces (Python with PyTorch) and
from Coldblood, as lossless PNG at 1920x1080, and the per-frame times behind [Speed](#speed). The scene
and its data are not part of this repository.

![Python on the left, Coldblood on the right](compare/sheet.png)

| Frame | PSNR | SSIM | PSNR after a 2 px blur |
|---|---|---|---|
| 122 | 36.9 dB | 0.861 | 43.8 dB |
| 170 | 35.7 dB | 0.853 | 43.2 dB |
| 217 | 35.5 dB | 0.818 | 42.7 dB |

The difference is the film grain, which each renderer draws from its own random numbers, and the
edges of the letters, which two different rasterizers draw. The blur removes most of the grain. To
compare two frames of your own:

```powershell
ffmpeg -i a.png -i b.png -lavfi ssim -f null -
```

## License

MIT. See [LICENSE](LICENSE).
