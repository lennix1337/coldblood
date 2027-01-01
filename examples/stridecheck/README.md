# Mesh contact check

Build with Blood 0.0.30 from this directory. No GPU is needed. The three input files stay outside Git.

```sh
mkdir -p ../../bin
blood build stridecheck.main -o ../../bin/stridecheck
cd ../../bin
for name in Fox CesiumMan CesiumMilkTruck; do
  curl -fL "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/$name/glTF-Binary/$name.glb" -o "$name.glb"
done
./stridecheck --dump > poses.txt
```

Omit `--dump` for metrics only. The optional stream is one frame per line at 30 fps: model, clip, slope,
curvature, 120 Hz tick, root XYZ and one column-major matrix per node. The check samples every tick, not
just the exported ones. It runs six seconds per shot, including acceleration and braking. The 12% grade is
along world Z; the curved paths change heading during the climb.

The Fox fixture uses the original position, joint and weight accessors 0, 2 and 3. Each paw's stance markers
come from its low backward sweep, including the two front **hand** joints. Measure the largest 3D displacement
of any skinned sole vertex (bottom 2 cm in bind space) from first touch, across each contact. Test penetration
on the full paw through the swing too. A missing paw, fewer than two sustained contacts, 10 mm of slide,
more than 10 mm penetration or a planted paw over 10 mm above the ground fails. The root must start and stop
at rest and turn on each arc. The joint step bound catches discontinuities, not artistic quality.

Reference: [a real fox in Berlin, 00:35–00:37](https://commons.wikimedia.org/wiki/File:Berlin_Fuchs_Turmstrasse_asv2024-04_video.webm).
Its torso passes over planted pads; the tail follows the change of direction. The sample's trunk, head and
limb sequence work, but the paws drift at different rates. Keep the rig and airborne motion, replace the
support trajectories and derive travel from all four contacts. The stylized gallop has more back flexion
than the reference walk. The reference is not bundled or used as a texture.

## Asset credits

- [Fox](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox): PixelMannen model
  ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)), animation and rig © 2014 tomkranis,
  conversion © 2017 AsoboStudio and scurest ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- [CesiumMan](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan) and
  [CesiumMilkTruck](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMilkTruck):
  © 2017 Cesium ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Cesium marks remain their owner's.

These licenses permit commercial use. The examples retime and repose the characters and animate the truck's axles.
