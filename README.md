# Coldblood

A GPU video renderer written in [Blood](https://github.com/anomalyco/blood). A scene is a small Blood
program: it sets a camera and a look for each frame, and Coldblood draws it on an NVIDIA card and
writes H.264.

**It replaces a Python and PyTorch renderer.** The old one made the frames of a documentary, but PyTorch
kept the memory of past frames: on a 12 GB card, one long render spilled over and held 24 GB of system
memory. Coldblood draws the same shot with no Python and no PyTorch, and the [frames match](#compare).

[![Watch the 29-second film: Coldblood against the Python renderer](compare/film.jpg)](https://github.com/lennix1337/coldblood/releases/download/film/coldblood-film.mp4)

Free for noncommercial use. Commercial use needs a paid license:
[buy one from $20 a month](https://coldblood.pages.dev/?utm_source=github&utm_medium=readme#price).

## Speed

The 106 second documentary opening (3191 frames, 1920x1080, 30 fps, 19 shots), drawn by both renderers
on an RTX 4070 SUPER with the same NVENC settings:

| | Python and PyTorch | Coldblood |
|---|---|---|
| Whole film with sound, one run | about 1 h 3 min | 47 s |
| Highest card memory in use | | 3.9 GiB |
| Highest process memory | | 0.70 GiB |

The Python figure adds its frame times (60 min), its painting clips (3 min) and its sound mix (7 s). It
ran shot by shot and waited for the card in between, so its start-up is not counted. The Coldblood figure
is the wall time of one run, start-up included; two runs gave 47.2 s and 47.3 s.

| Kind of shot | Frames | Python, ms per frame | Coldblood, ms per frame | Times faster |
|---|---|---|---|---|
| Landscape with solids (people, cabins) | 569 | 5728 | 10.6 | 539 |
| Landscape with water or ice | 252 | 958 | 6.2 | 154 |
| Paintings and prints | 618 | 300 | 9.9 | 30 |
| Still pictures | 645 | 57 | 4.1 | 14 |
| Planet | 1107 | 64 | 4.3 | 15 |

The smallest gain of any shot is 10 times per frame. Card memory is the whole card as the CUDA driver
reports it after each frame, so it includes about 0.75 GiB used by the desktop. Every frame of every run
is in [`compare/frames.csv`](compare/frames.csv); the Python painting rows there only read the ready clips.

This is a first version. The list of what is missing is below.

![Four frames of the lake example](examples/lake/frames.jpg)

## What runs

- **[3D models](examples/stage):** glTF and GLB, skeletal and morph animation, path-traced light that
  bounces, glass, clear coat and thin cloth, lamps and projectors in haze and dust, a real lens with shaped
  blur, and a guided denoiser, with or without the landscape. See the [showpiece film](examples/showpiece).
  [proof](examples/proof) prints how much light each kind of surface returns in a room that is white on every side.
- **Landscape:** height fields (a detailed one near, a coarse one far), stamped trees and box houses,
  sky and clouds, sun shadows, water with waves and reflections, height fog. The scene chooses the
  colours of ground, rock and foliage, and can lay snow.
- **Solids:** signed-distance cabins and crosses, lit like the landscape, with shadows on the ground.
- **Particles:** chimney smoke, falling snow, drifting wind ribbons, stars, dots that pulse on a place.
- **Planet:** a globe from your own equirectangular pictures (day, night, relief), lines along parallels, a
  current, a graticule, a map of your own laid on it (colour and opacity), and a piece of it raised into 3D
  relief.
- **Pictures:** still images as flat sheets that a camera flies over, in 3D, with depth of field. Very large
  JPEGs are decoded at a fraction of their size (Windows only).
- **Paintings and prints:** a painting split into depth planes that move against each other, or a print lit
  by a candle on a wooden table, with lines underlined in red chalk and snowflakes in front. The planes need the ONNX Runtime library (1.17 or
  newer) and a Depth Anything V2 model in ONNX form, which you supply.
- **Compositing:** film-time FFmpeg sources and GPU layers with masks, mattes, keys, depth,
  transitions and `.cube` grade. Export H.264, 10-bit HEVC or ProRes 422 HQ.
  See the [Cold Orbit trailer](examples/compositing/README.md).
- **Finish:** bloom, filmic curve, colour grade, vignette, grain, fade.
- **Sound:** 16-bit WAV in and out, resampling, Butterworth filters, convolution reverb, and loudness set by
  ffmpeg.
- **Text:** TrueType labels with a soft shadow, plates behind text and flat rules.
- **Timeline:** named shots, one video file per shot, joined at the end. A render that stops resumes
  at the first unfinished shot. Single frames can be saved as PNG.
- **Frames of your own:** a frame can be handed over as raw RGB bytes, for example read from another clip.
- **Films with sound and subtitles:** mix WAV and other audio clips on the film clock, master the mix, and join it as AAC.
  Burn SRT or timed words over the picture, export `picture.srt`, and optionally mux a selectable subtitle track.
- **Talking to camera:** cut a raw take from timed words into an editable cut file, clean the voice, keep the
  face framed with an ONNX face detector, move the person between full frame, circle and split screen, and
  burn word-by-word captions and cutaways, in 9:16, 16:9 or 1:1. See [talking](examples/talking).
- **Animated maps:** load GeoJSON countries, fly between places in Mercator or equal-area projection, draw moving routes,
  and blend the existing globe into a tilted map. See [The Atlantic Crossing](examples/map).
- **Layers in space:** any layer source (clip, picture, canvas, text) drawn into four corners in true perspective,
  with mipmaps and anisotropic filtering, and flat cards in 3D with a camera, motion blur and depth of field.
- **Screen tracking:** a green screen is found and followed through footage, and a new picture goes in behind the
  fingers, under the reflections of the glass, with the footage's blur and grain. A textured flat surface can be
  followed from its four corners. The track is a text file that can be corrected by hand. See
  [the tracked phone](examples/tracked-phone).
- **3D from flat art:** SVG paths and font outlines extruded with a bevel or inflated, blocks and other solids by
  the thousand, metal, glass, plastic and matte, soft shadows on a studio floor or on a surface of the footage.
  Drop, bounce, scatter and assemble from the time alone. See [the blocks](examples/blocks).
- **Output:** any frame size and frame rate per scene; H.264 by NVENC in bt709.
- **2D shapes:** antialiased paths with holes, per-corner radii, linear, radial, conic and picture
  paints, strokes with caps, joins, dashes and partial drawing, soft shadows, frosted glass, nested
  clips, groups, shape morphing, SVG path data and simple SVG files.
- **Type:** wrapped and aligned paragraphs with mixed styles, titles drawn from outlines (sharp at any
  zoom), reveals by letter, word or line, rolling counters, typewriter, highlighted code, pictures
  inline. Left to right only.
- **Motion:** easings, springs, keyframe tracks, stagger, beat times and a 2D camera that never shows
  past the edge of its scene.
- **Interface pieces:** phone and browser frames, cursor, controls, lists, cards, chat, notification,
  charts, stickers, confetti, social post, vertical feed, comments and end card. See the
  [app launch ad](examples/app-ad) and the [sheet of every piece](examples/pieces).
- **Hand-drawn:** wobbly outlines and hatching, handwriting and TeX formulas written stroke by stroke,
  chalk or pen. See the [whiteboard explainer](examples/whiteboard).

The example uses the landscape, smoke, finish, text and timeline. The other parts draw and mix a 106 second
documentary that is not in this repository; they have no example yet.

## Not there yet

Playing or recording audio. Models with compressed geometry, extra UV sets,
or the sheen, anisotropy and iridescence extensions. HDR output. macOS and non-NVIDIA cards are not supported.

On [Linux](#linux), these are missing:

- a native install has not been tried: Linux was tested under WSL2 only;
- under WSL2, two renders of the showpiece ended with a segmentation fault after every file was written. The
  cause is not known, and later runs did not repeat it;
- decoding very large JPEGs at a fraction of their size (`large_jpeg`) stops with a message;
- the scripts that fetch the footage and models of some examples (`prepare.ps1`, `fetch.ps1`) are written for
  Windows. Run them there and copy the folders, or download the files they list.

## Build

Coldblood runs on Windows and on [Linux](#linux), with an NVIDIA GPU.

### Windows

You need Windows x64 and an NVIDIA GPU with a recent driver (tested: RTX 4070 SUPER, driver 621.24). The denoiser of the 3D models needs driver 590 or newer;
without it, set `denoise: false` in `Cast`. You also need:

- Visual Studio 2022 Build Tools with "Desktop development with C++" and "C++ Clang tools";
- Git (the first build fetches the locked Blood packages);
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

### Linux

You need Linux x86_64 and an NVIDIA GPU with its driver. Tested on Ubuntu 24.04 under WSL2 (RTX 4070
SUPER, Windows driver 621.24); not tested on a native Linux install. On Ubuntu:

```sh
sudo apt install clang-18 curl unzip git ffmpeg fonts-liberation fonts-dejavu-core
```

One command builds a program and renders its film. This one makes a ten second map film with sound,
`out/map/picture.mp4`:

```sh
./build.sh examples/map bin -- --out out/map
```

Without `--` and what follows it, `build.sh` only builds: `./build.sh` makes `examples/lake` into `bin/`.
It downloads the Blood compiler and NVRTC 12.4 into `~/.cache`, checks their SHA-256, and puts NVRTC and
the CUDA kernels beside the program.

Compared with Windows on the same machine, frames that are drawn from code and text alone are identical when
the fonts are the same. The finished video files differ slightly, because the two FFmpeg builds encode them:
46 to 50 dB PSNR, which the eye does not see. Three things change the picture itself:

- **Fonts.** The examples name Windows fonts. On Linux a missing one is replaced by a Liberation or DejaVu
  face, and the program says which. For the same letters as on Windows, set `COLDBLOOD_FONTS` to a folder
  that has those fonts (under WSL2, `/mnt/c/Windows/Fonts`).
- **Textures of 3D models.** Windows decodes their PNG and JPEG files itself; Linux uses FFmpeg, whose JPEG
  pixels come close but are not identical. In the [showpiece](examples/showpiece) this is what differs: with
  the textures decoded by Windows and copied over, its still of the ship was identical on both systems.
- **Filmed input.** Each FFmpeg build decodes video a little differently.

These figures were measured under WSL2 while Linux support was written. The showpiece film was rendered before
the last change to how Linux scales the colour of a JPEG texture; that change moved its two test stills by less
than 0.3 dB. The render log has no memory figure on Linux: that column is 0.

The face detector of [talking](examples/talking) and the depth model of the paintings (not tried on Linux)
need ONNX Runtime: take `libonnxruntime.so` from its [releases](https://github.com/microsoft/onnxruntime/releases) and give
it with `--ort`.

The denoiser of the 3D models loads `libnvoptix.so.1`, which the NVIDIA Linux driver installs. **WSL2 does
not ship it.** There, take the files from the Linux driver of the same branch (tested: 620.73.04, with
Windows driver 621.24):

```sh
curl -fLO https://download.nvidia.com/XFree86/Linux-x86_64/620.73.04/NVIDIA-Linux-x86_64-620.73.04.run
sh NVIDIA-Linux-x86_64-620.73.04.run -x --target nvidia-linux
mkdir -p ~/optix
for f in libnvoptix.so libnvidia-rtcore.so libnvidia-gpucomp.so libnvidia-ptxjitcompiler.so; do
  cp nvidia-linux/$f.620.73.04 ~/optix/
done
cp nvidia-linux/nvoptix.bin ~/optix/
ln -s libnvoptix.so.620.73.04 ~/optix/libnvoptix.so.1
export LD_LIBRARY_PATH=~/optix${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

## Run

On Linux the program is `bin/lake`, without `--nvrtc`; the options are the same. It finds its kernels and NVRTC
through `/proc`: on a system without it, give `--kernels` and `--nvrtc`.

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
| `--nvrtc FILE` | NVRTC library, when it is not on `PATH` (Windows) or beside the program (Linux) |

Each render writes `out\timings.csv`: time per frame, video memory in use and peak process memory.

## Write a scene

Copy `examples/lake` to `examples/yours`, rename the package, and build it with
`build.ps1 -Package examples/yours` (Linux: `./build.sh examples/yours`). The engine is not edited. A scene:

1. builds its `Grid`s (heights in metres above the water) and stamps trees and houses on them;
2. opens an `Engine` with its frame size and uploads the grids with `engine.landscape`;
3. calls `coldblood.render` with a list of `Shot`s and a function that draws one frame:
   `draw_landscape`, `finish`, then `stamp` for text.

[`examples/lake/main.blood`](examples/lake/main.blood) does all of this in one file.

## What is Blood and what is CUDA C

- **CUDA C** (`kernels/`): everything that runs per pixel or per particle on the GPU: ray march,
  shading, sky, water, fog, solids, planet, relief, pictures, particle splats, bloom, grade and text
  compositing. NVRTC compiles it when the program starts.
- **Blood** (`engine/`, `examples/`): everything else: loading CUDA, NVRTC and ONNX Runtime, GPU memory,
  camera, grids, particle motion, text rasterizing, data and picture readers, the inpainting behind the
  depth planes, sound, timeline, resume and the encoder.

## Compare

`compare/` holds three frames of one shot from the renderer this replaces (Python with PyTorch) and
from Coldblood, as lossless PNG at 1920x1080, and the per-frame times behind [Speed](#speed). The scene
and its data are not part of this repository.

![Python on the left, Coldblood on the right](compare/sheet.png)

| Frame | PSNR | SSIM | PSNR after a 2 px blur |
|---|---|---|---|
| 122 | 36.9 dB | 0.853 | 43.2 dB |
| 170 | 35.7 dB | 0.846 | 42.4 dB |
| 217 | 35.5 dB | 0.810 | 41.9 dB |

The difference is the film grain, which each renderer draws from its own random numbers, and the
edges of the letters, which two different rasterizers draw. The blur removes most of the grain. To
compare two frames of your own:

```powershell
ffmpeg -i a.png -i b.png -lavfi ssim -f null -
```

## License

Free for noncommercial use, with credit: [PolyForm Noncommercial 1.0.0](LICENSE). Keep the
`Required Notice` line in every copy.

**Commercial use needs a paid license.** That includes videos that earn money. It starts at
$20 a month or $199 a year for one person: see [COMMERCIAL.md](COMMERCIAL.md).

Commits up to `f147b12` were published under MIT and stay under MIT. Files in `examples` that came from
other authors keep the licenses named there.
