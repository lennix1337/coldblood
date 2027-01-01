# Stride

Blood 0.0.30, glTF 0.7.0. No graphics, window, OS or avatar dependency. `bake` takes a validated glTF document,
its resolved buffers, a `Rig`, a `Path` and a `Ground`. World matrices are ready for `gltf.skin_matrices` or
rigid meshes. The rest pose must stand on y=0 facing +Z. `scale` converts asset units to metres.

- Name the direct hip, knee and ankle indices per leg. Set `foot` to the ankle or its distal child.
  Measure `strike` and `stance` as fractions of one in-place cycle. The speed fit uses each foot's backward
  displacement over this interval. `cadence` retimes both the clip and the distance curve. The gait is not
  inferred from node names. Configure `bend` as +1 for a forward knee, −1 for a backward elbow.
- The path eases in and out, turns by `curvature` radians per metre and optionally idles for `hold` seconds.
  `end_here` puts the stop rather than the start at `(x,z)`. Height samples are row-major cell centres.
  Plan a walkable path inside the grid: the solver does not route around obstacles. The two-link solve allows
  extension when the pose cannot reach an anchor. It does not model muscles, limits or collisions.
- Each wheel turns about the lateral axis through its node's pivot. Specify its radius in metres and the
  vehicle's `roll_speed` in m/s. Spring tips lag their parent with a fixed-step damped Verlet solve.
- `Track.pose(seconds)` interpolates the 120 Hz bake without replaying it. Bake short shots, not a whole
  feature at once: storage is proportional to node count times duration. `sample` and `blend` also work
  separately; the blend is for local skeletal TRS on the same hierarchy, not morph weights.

## Proposal for pi-avatar (not a change to that project)

Use `stride` as the single motion dependency. Keep the VRM bone map, action selection, expression and outfit
layers, collision volumes, cloth constraints and balance rules in the avatar. Map VRM joints to `Leg` and
`Spring` once at import. Use the shared cycle clock, contact solve and slope sampling in place of the ordinary
ground-walk part of `gait.blood`; keep authored root curves for jumps and ice. Reuse the quintic `Rest` fade
from `motion.blood` through `ease`, keeping velocity carry-over for interrupted gestures. The fixed-time,
length-projected tip update comes from `springs.blood`; keep avatar-specific wind and collision passes there.
Before switching live playback, expose the bake's single-step state for streaming and compare interrupted walks,
turns and hair against the existing avatar captures. Do not bake a desktop session in advance.

Coldblood uses a workspace path, pinned by its checkout. For the first consumer, use a full reviewed commit
in `Dep { name: "stride", source: .Git { url: "https://github.com/lennix1337/coldblood.git", path: "stride", rev: "<full commit>" } }`.
Commit the consumer lockfile and run its checks with `--frozen`. Advance the revision only after the same
revision passes the mesh checker and avatar captures. Never vendor a second copy of the solver.
