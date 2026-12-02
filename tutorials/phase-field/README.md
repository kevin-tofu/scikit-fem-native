# Standalone phase-field tutorials

These examples solve phase-field problems with `skfemntv` assemblers and
SciPy only. They do not import `kktkit`.

The folder contains two small layers:

- `phase_field_tutorials_shared.py` provides tutorial-sized block Newton and
  transient loops, mass diagnostics, triangulation, and shared MP4/GIF output.
- `cahn_hilliard_native.py` and `solidification_native.py` define the model,
  build the `skfemntv` assembler, and call those shared helpers.

The helper module is shared by these two `skfemntv` tutorials. The `kktkit`
examples keep their own transient solver path.

The local Newton routine is deliberately kept in tutorial code. It shows how
to use the public assembled residual and tangent blocks directly; production
applications can instead use `kktkit`'s coupled Newton and transient drivers.

## Run

From the repository root, with NumPy, SciPy, Matplotlib, FFmpeg, and the native
package built or importable:

```bash
PYTHONPATH=python python tutorials/phase-field/cahn_hilliard_native.py \
  --output tutorial-output/phase-field/cahn-hilliard-native.png \
  --animation-output tutorial-output/phase-field/cahn-hilliard-native.mp4

PYTHONPATH=python python tutorials/phase-field/solidification_native.py \
  --output tutorial-output/phase-field/solidification-native.png \
  --animation-output tutorial-output/phase-field/solidification-native.mp4
```

Both defaults use 60 backward-Euler steps on a small mesh. The CH example
checks conservation of total phase mass. The solidification example reports
Newton iterations for each coupled phase/temperature step. Increase mesh size
and step count for more detailed animations.

## Layering

`skfemntv` owns the constitutive element kernels, basis geometry, sparse
assembly, residuals, and tangent blocks. This folder owns only tutorial
initial conditions, a compact SciPy Newton loop, transient history collection,
and visualization. `kktkit` remains responsible for its reusable coupled
nonlinear and transient solver APIs.
