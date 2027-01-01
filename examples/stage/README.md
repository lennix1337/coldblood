# The last lamp

A fox stops to listen on a winter trail. Four shots, ten seconds, 1920×1080 at 24 fps.
The models are not in this repository. From the repository root in PowerShell:

```powershell
$models = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models'
foreach ($name in 'Fox', 'Lantern') {
    curl.exe -fL "$models/$name/glTF-Binary/$name.glb" -o "$name.glb"
}
powershell -ExecutionPolicy Bypass -File build.ps1 -Package examples/stage
.\bin\stage.exe --out out/stage --nvrtc nvrtc\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll
```

Open `out/stage/picture.mp4`. Use `--at 1,2,5,8` for one still per shot. `--hdr sky.hdr`
replaces the procedural sky with a floating-point equirectangular environment for the background,
reflections and diffuse lighting on the models. The scene's sun still supplies direct light.

## Using other models

- `Models.open` takes a list of paths and a list of model indices to reserve space for. For example,
  `[0u64, 1u64, 1u64]` reserves one instance of the first file and two of the second. Geometry and
  textures share one device allocation. Call `close` after rendering.
- Each `Instance` selects a model and optionally an animation clip (zero-based, `-1` for the rest pose).
  Set `time` in clip seconds at shutter open. Loop it in the scene if needed. Set `at` in metres, `yaw`
  in radians, `velocity` in metres per second and `speed` in clip seconds per film second.
- For grounded movement, call `cast.follow(model, rig, path, grid)` before rendering. Select the resulting
  zero-based `track` instead of `clip` on the instance; leave its placement at identity. Each track samples
  the same height field and solves the pose at both shutter ends. `cast.position` supplies the root for the
  camera and lights. See [Stride](../../stride/README.md) and the [mesh checker](../stridecheck/README.md).
- `Lens.camera` uses a 36 mm wide sensor. Animate `focus` in metres for a focus pull. Set `f_stop` to
  zero for a pinhole. `shutter` is an angle in degrees; provide cameras for the beginning and end of
  the exposure. The renderer interpolates camera axes and vertex positions between shutter endpoints.
- `Engine.draw_models` traces the whole frame. Pass `.Some(land)` for a landscape or omit it for sky
  alone. Set `Exposure.samples` for the number of rays per pixel. Samples accumulate within each frame,
  with a depth- and colour-aware filter, no frame history. Finish with the usual `engine.finish`.
- `Look` supplies the sun and haze. Up to 16 additional `Light`s use linear RGB intensity and inverse
  square falloff. Set `radius` in metres for a disk emitter, or zero for a point. Set `cone` to the
  cosine of the outer half-angle for a spot. `direction` points away from the light.

The loader uses [blood-gltf 0.7.0](https://github.com/TON14/blood-gltf/tree/v0.7.0) and Windows Imaging
Component (FFmpeg on Linux). It reads uncompressed glTF 2.0 triangles, embedded data or relative files, PNG/JPEG textures,
metallic-roughness materials, alpha cutouts and stochastic transparency. It uses the first UV set with
bilinear repeat sampling, derives tangent frames from triangles and takes four skin weights per vertex.
It does not implement material extensions, texture transforms, compressed geometry or extra UV sets.
Blood samples the clips, skins the vertices and builds the BVH each frame. CUDA traces the rays.

## Credits

- [Fox](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox): model by PixelMannen
  ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)), rigging and animation © 2014 tomkranis,
  glTF conversion © 2017 @AsoboStudio and @scurest ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  The scene scales, places, lights and renders the model and blends its three clips with foot locking and tail motion.
- [Lantern](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Lantern): © 2017 Microsoft,
  initial version by sbtron ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)).
