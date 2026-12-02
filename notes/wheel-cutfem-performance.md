# Elastic wheel CutFEM performance checkpoint

This records the initial-state elastic-wheel CutFEM profiling and optimizations.
It is not a reproduction of the paper's shape optimization.

## Changes

- `CutCellBasis` builds point-to-DOF and full-cell DOF maps only when requested.
  Assembly and memory preflight use active-cell data directly.
- `InteriorFacetBasis.tet_p1_pair` constructs both TetP1 traces in one batched
  geometry pass and reuses the volume basis.
- Affine Tet4 `LevelSet.cut_quadrature` uses a two-pass native kernel that
  pre-counts outputs and writes into final NumPy arrays. Other element types
  retain the Python path.
- The wheel example logs current RSS, process peak RSS, incremental peak,
  elapsed time, and quadrature counts at each stage. It can stop after
  CutCellBasis construction for safe large-mesh profiling.

## Coarse-mesh comparison

The comparison used `/tmp/wheel-torsion-coarse.msh` (3,929 tetrahedra, 1,101
nodes, 3,303 displacement DOFs), quadrature order 1, and a SciPy direct solve.
The baseline used two ordinary `InteriorFacetBasis` instances; the optimized
run used `InteriorFacetBasis.tet_p1_pair`.

| Measurement | Two ordinary facet bases | Batched paired basis |
| --- | ---: | ---: |
| Total elapsed time | 11.1 s | 3.4 s |
| Peak RSS | 157.1 MiB | 144.6 MiB |
| Ghost-basis stage elapsed | 10.7 s | 2.9 s |
| Ghost-basis stage peak increase | 10.6 MiB | 7.5 MiB |
| Ghost assembly stage peak increase | 27.0 MiB | 22.5 MiB |

The VTU outputs had identical connectivity, level set, and cell classification.
The displacement maximum absolute difference was `5.8e-15`. The ghost-matrix
relative Frobenius difference was `4.8e-16` (maximum absolute difference
`3.1e-25`).

With native Tet4 cut quadrature, a complete SciPy solve on the same mesh matched
the saved Python-quadrature baseline with displacement maximum absolute
difference `8.9e-15` and relative L2 difference `6.9e-15`. PETSc 3.25.4 was
also tested on this coarse mesh: GAMG/GMRES converged in 103 iterations to
relative residual `1.03e-9`; its displacement relative L2 difference from the
SciPy solution was `4.6e-8`.

## Reference-mesh profile

`/tmp/Wheel_3d-reference.msh` has 1,242,266 tetrahedra and 219,749 nodes. Both
profiles used quadrature order 1. The Python profile used the previous per-cell
implementation; the native profile used the Tet4 kernel. They stopped after
CutCellBasis construction to avoid assembling a 3.7-million-DOF system before
estimating matrix memory.

| Stage | Python cut quadrature | Native Tet4 cut quadrature |
| --- | ---: | ---: |
| Cut-quadrature elapsed time | 230.5 s | 1.4 s |
| Peak RSS after quadrature | 1,480.5 MiB | 967.7 MiB (mesh-load peak) |
| Current RSS after quadrature | 977.2 MiB | 503.0 MiB |
| Peak RSS after CutCellBasis | 2,100.7 MiB | 2,046.0 MiB |
| Current RSS after CutCellBasis | 1,920.6 MiB | 1,866.1 MiB |

The native kernel gave about a 165x cut-quadrature speedup and reduced current
RSS at that stage by about 474 MiB. Lazy DOF maps avoid an estimated 294 MiB of
duplicated point and full-cell maps. Per-quadrature shape and gradient
tabulation remains the largest basis-memory cost.

The reference-mesh profile can be repeated without matrix assembly or solve:

```bash
python examples/wheel_torsion_cutfem_assembly.py \
  /path/to/Wheel_3d.msh --quadrature-order 1 --solver scipy \
  --stop-after-cut-basis
```

The reference-scale initial state uses PETSc/MUMPS by default (the original
GridapTopOpt driver uses a direct PETSc LU solve). Reserve roughly 20 GiB peak
memory and run:

```bash
python examples/wheel_torsion_cutfem_assembly.py \
  /path/to/Wheel_3d.msh --quadrature-order 1 \
  --assembly-memory-limit-gib 12 \
  --output tutorial-output/wheel/Wheel_3d-initial-state.vtu
```

The PETSc-enabled `kktkit-opt` environment imports `petsc4py`. The reference
matrix was budgeted before solving: the reduced system has shape
`(582084, 582084)` and 26,120,765 nonzeros. Assembly completed in 124.2 s;
peak RSS was about 6.6 GiB. The process then used about 7.5 GiB during the
iterative solve.

The first reference solve with GMRES/GAMG and no elasticity near-nullspace
reached 2,000 iterations with relative residual `2.050` and diverged. Supplying
the six rigid-body modes (three translations and three rotations) as the
matrix near-nullspace reduced the coarse-mesh GAMG solve from 103 to 21
iterations (`1.584e-9` relative residual), but the reference mesh still
reached 2,000 iterations with residual `0.306`. The original Julia example
uses a direct PETSc solve (`preonly` + LU + SuperLU_DIST), so the reference
mesh was then solved with the locally available PETSc/MUMPS direct solver.
MUMPS converged in one solve with relative residual `1.741e-13`; solve plus
assembly took 1,248.9 s and peak RSS was 19,228.7 MiB. The output VTU contains
219,749 points and 1,242,266 tetrahedra; all displacement values are finite,
and maximum displacement magnitude is `3.3608` in the mesh's length units.
The file is `tutorial-output/wheel/Wheel_3d-initial-state.vtu`.

The wheel source confirms the ghost-penalty coefficient is
`1e-7 * (lambda + mu) * h^3`; this implementation matches that expression.
The reference-scale initial-state solve is now validated with MUMPS. The
iterative GAMG path remains unsuitable at this mesh resolution and is not the
solver used for the saved reference result.

## Verification and next bottleneck

Regression tests compare native and Python Tet4 quadrature cellwise moments
through the requested polynomial order, normals, total measure, and inside /
outside partition. They also compare CutCellBasis assembly and the paired
interior-facet traces. Tests used this checkout's Python source plus a freshly
built extension in `/tmp`, because the active editable installation points to
another source tree and had a stale extension.

At reference scale, cut quadrature is no longer the dominant runtime. Memory
preflight, sparse assembly, and the direct PETSc/MUMPS solve are confirmed.
The solve requires about 19 GiB peak RSS, so a machine with less available
memory should use the preflight and assembly-only modes before attempting it.
