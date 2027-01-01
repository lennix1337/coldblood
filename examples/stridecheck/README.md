# Mesh contact check

Build with Blood 0.0.30 from this directory. No GPU is needed. The three input files stay outside Git.

```sh
set -e
mkdir -p ../../bin
blood build stridecheck.main -o ../../bin/stridecheck
cd ../../bin
for name in Fox CesiumMan CesiumMilkTruck; do
  curl -fL "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/$name/glTF-Binary/$name.glb" -o "$name.glb"
done
sha256sum -c - <<'HASHES'
d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7  Fox.glb
b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9  CesiumMan.glb
09371b34608116de5842d23abe260bf11acf3e1554daf334a647eb566eee5c49  CesiumMilkTruck.glb
HASHES
./stridecheck
```

Each six-second shot includes acceleration and braking. Check every 120 Hz tick and halfway between ticks
through `Track.pose`, including the half-tick shutter close at 24 fps with a 180-degree shutter. The fox
walks and runs on flat ground, turns uphill on a 12% grade and crosses a 12% side slope.

Select each foot by bind-space position, not joint order. Fox uses position, joint and weight accessors
0/2/3; CesiumMan uses 3/1/5. Skin all four influences. Measure the largest 3D displacement of each sole
vertex (bottom 2 cm) from first touch. Check penetration in the bottom 10 cm throughout swing too.
A missing sole, fewer than two sustained contacts, 10 mm of slide, more than 10 mm penetration or a planted
foot over 10 mm above the ground fails. The truck check looks for wheel rotation during cruise, not tire grip.
The root must start and stop at rest and turn on each arc. The joint step bound catches discontinuities,
not artistic quality.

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
