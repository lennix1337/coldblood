# Coldblood

A GPU video renderer written in [Blood](https://github.com/anomalyco/blood). A scene is a small Blood
program: it sets a camera and a look for each frame, and Coldblood draws it on an NVIDIA card and
writes H.264.

**It replaces a Python and PyTorch renderer.** The old one made the frames of a documentary, but PyTorch
kept the memory of past frames: on a 12 GB card, one long render spilled over and held 24 GB of system
memory. Coldblood draws the same shot with no Python and no PyTorch, and the [frames match](#compare).

This is a first version. It draws landscapes with text. The list of what is missing is below.

![Four frames of the lake example](examples/lake/frames.jpg)

## What runs

- **Landscape:** height fields (a detailed one near, a coarse one far), stamped trees and box houses,
  sky and clouds, sun shadows, water with waves and reflections, height fog. The scene chooses the
  colours of ground, rock and foliage, and can lay snow.
- **Particles:** chimney smoke.
- **Finish:** bloom, filmic curve, colour grade, vignette, grain, fade.
- **Text:** TrueType labels with a soft shadow.
- **Timeline:** named shots, one video file per shot, joined at the end. A render that stops resumes
  at the first unfinished shot. Single frames can be saved as PNG.
- **Output:** any frame size and frame rate per scene; H.264 by NVENC in bt709.

The engine also holds code for falling snow, drifting ice, point lamps, footprints, ground shadows of
people and a darkening plate behind text. No scene here uses it and it is not verified yet.

## Not there yet

Solid 3D objects, a globe and maps, image and document planes, image and video input, compositing of
layers, subtitles, audio. Linux, macOS and non-NVIDIA cards are not supported.

## Build

You need Windows x64 and an NVIDIA GPU with a recent driver (tested: RTX 4070 SUPER, driver 621.24), and:

- [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28): unzip
  `blood-0.0.28-windows-x86_64.zip` and put the folder with `blood.exe` on `PATH`;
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
  shading, sky, water, fog, particle splats, bloom, grade and text compositing. NVRTC compiles it when
  the program starts.
- **Blood** (`engine/`, `examples/`): everything else: loading CUDA and NVRTC, GPU memory, camera,
  grids, particle motion, text rasterizing, data readers, timeline, resume and the encoder.

## Compare

`compare/` holds three frames of one shot from the renderer this replaces (Python with PyTorch) and
from Coldblood, as lossless PNG at 1920x1080. The scene and its data are not part of this repository.

![Python on the left, Coldblood on the right](compare/sheet.png)

| Frame | PSNR | SSIM | PSNR after a 2 px blur |
|---|---|---|---|
| 18 | 36.9 dB | 0.862 | 43.7 dB |
| 58 | 35.7 dB | 0.854 | 43.2 dB |
| 115 | 35.5 dB | 0.813 | 42.6 dB |

The difference is the film grain, which each renderer draws from its own random numbers, and the
edges of the letters, which two different rasterizers draw. The blur removes most of the grain. To
compare two frames of your own:

```powershell
ffmpeg -i a.png -i b.png -lavfi ssim -f null -
```

## License

MIT. See [LICENSE](LICENSE).
