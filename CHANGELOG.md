# Changelog

## Unreleased

## 0.4.8 - 2026-12-02

- Add reusable Allen--Cahn, Cahn--Hilliard, chemoelastic, and anisotropic
  solidification element kernels and assemblers, including latent-heat coupling.
- Add kktkit-free Cahn--Hilliard and solidification tutorials with a shared
  SciPy Newton solver and animation helpers; publish the phase-field gallery
  and MP4 examples in the documentation.
- Add explicit Maxwell weak forms and reusable element-local material kernels,
  while retaining standalone finite-strain, Hill48, mortar-contact, and fatigue
  APIs.
- Expand native CutFEM quadrature, interior-facet/DG assembly, shifted-Heaviside
  and crack-tip XFEM enrichment, with matching regression examples and tests.

## 0.4.7 - 2026-11-28

- Fix fatigue tutorial imports so its regression test also runs from isolated
  wheel-test working directories.

## 0.4.6 - 2026-11-28

- Add shifted-Heaviside XFEM and crack-tip enrichment for 2D Mode-I crack
  benchmarks, including cut-cell elastic assembly and regression coverage.
- Add a GridapTopOpt wheel level-set comparison and reproducible crack-growth
  and Paris-law fatigue tutorials with per-step VTU output.
- Add a CutFEM symmetric-gradient/divergence kernel and support for interior
  facet normal-gradient forms used by ghost-penalty stabilization.
- Add a Total-Lagrangian St. Venant–Kirchhoff thermoelastic material and Tet assembly for mechanical and thermal residual/tangent blocks.
- Export reusable linear, thermal, and surface weak forms, and provide their parity and finite-difference regression tests.
- Add reusable element-local linear elasticity, thermal, surface-load, J2, and
  St. Venant–Kirchhoff kernels. These APIs return element contributions and leave
  global DOF scatter and multiphysics/contact coupling to the calling solver.
- Add regression tests comparing local kernels with `skfemntv` forms and
  finite-difference checks of nonlinear tangents.

## 0.4.4 - 2026-11-11

- Add native mortar-contact and rigid-profile operators used by sheet-forming
  workflows, together with mesh/contact geometry support.
- Add finite-strain material APIs, including Hill48 plasticity and its analytic
  tangent, and expand nonlinear contact continuation coverage.
- Improve scikit-fem API parity for H1 forms and solver utilities; add direct
  compatibility tests for the supported paths.

## 0.4.3 - 2026-11-08

- Make `trace(grad(u))` and `trace(sym_grad(u))` reduce to the native
  divergence form, matching scikit-fem's symbolic H1 helper behavior.
- Support element or quadrature coefficients on divergence bilinear forms,
  including the volumetric term in isotropic elasticity.
- Add a scikit-fem parity test for element-weighted elasticity forms.

## 0.4.1 - 2026-11-08

- Align Hex1/Hex2 element DOFs, `MeshHex.init_tensor` connectivity, and
  hexahedral face topology with scikit-fem's local ordering.
- Add higher-order affine triangular and tetrahedral Nedelec H(curl) spaces
  through N3 to `Basis`/`asm`, including interpolation and orientation handling.
- Expand H(curl) examples and parity tests; verify Hex local DOFs and oriented
  face coordinates against scikit-fem.

## 0.3.8 - 2026-10-22

- Replace the license file with the canonical Apache-2.0 text and align the
  README badge and NOTICE with the package license metadata.

## 0.3.7 - 2026-10-22

- Synchronize the optimizer and standalone implementations while preserving
  line-element and C++ bindings from the standalone package.
- Expose selected affine RT0 H(div) `Basis`/`asm` forms, including RT0-DG0
  divergence coupling, and check them in the native test suite.
- Fix nonlinear CSR scatter's signed-index dtype detection on Windows.
- Keep the reported memory-calibration peak at least as high as sampled RSS
  when operating-system peak counters lag the current reading.
- Keep unsupported scikit-fem parity cases visible as explicit pytest skips;
  passing cases in the same modules remain active.

## 0.3.6 — 2026-10-17

- Add a runnable electrostatic potential visualization with electric-field
  arrows and a regression test for the parallel-plate example.
- Include example PNG assets in source distributions.
- Clarify the boundary between scalar H1 electrostatics and experimental
  H(curl) edge-element APIs.

## 0.3.5 — 2026-10-17

- Add native H(div), nonlinear material, point-evaluation, mesh-topology, and
  extended assembly bindings and compatibility coverage.
- Expand the public Python exports and runtime capability metadata for the
  newly supported native paths.

## 0.3.4 — 2026-10-16

- Add native acceleration coverage for basis tabulation, composite DOFs,
  curved surfaces, cut quadrature, mesh promotion/topology, and point
  evaluation.
- Expand scikit-fem compatibility tests and backend benchmarks.
- Keep solver utilities under `skfemntv.utils` instead of exporting them from
  the package root.

## 0.3.3 — 2026-10-15

- Add the machine-readable compatibility manifest and parity helpers for the
  supported scikit-fem API surface.
- Add point evaluation, mesh I/O, refinement/restriction compatibility, and
  expanded P2 assembly coverage.

## 0.3.2 — 2026-09-26

- Update the project license metadata and license text to Apache-2.0.
- Align the standalone `scikit-fem-native` repository with the packaged
  `optimizer/packages/skfem-native` copy.

## 0.3.1 — 2026-08-21

- Align package distribution rename to `scikit-fem-native` with canonical
  documentation and repository metadata references.
- Fix remaining project metadata and docs links to avoid inconsistent
  `skfem-native` / `scikit-fem-native` navigation during user onboarding.

## 0.3.0 — 2026-08-13

### Added

- Experimental lowest-order Nedelec H(curl) vertical slices for affine
  triangles and tetrahedra, including oriented edge DOFs, covariant Piola
  mapping, interpolation, quadrature evaluation, boundary constraints, vector
  loads, and reusable mass/curl-curl/Maxwell assembly.
- A threaded native TetN1 integration kernel and native edge-topology/CSR setup
  kernels, with explicit application-owned thread control.
- Conservative memory preflight for the dedicated H(curl) assemblers and
  recorded TetN1 performance and memory calibration benchmarks.
- Typed-form support for multiple coefficients, coefficient components, and
  scalar anisotropic gradient contractions.
- Machine-readable capability declarations and explicit errors for unsupported
  mathematical operations.
- Documentation and compatibility examples for scikit-fem-style workflows.

### Changed

- Vectorized TriN1 basis mapping and moved size-dependent edge numbering and
  CSR setup loops to native code.
- Stabilized public tensor layouts: component-first public coefficient/basis
  views and entity-first private native storage are documented explicitly.
- Expanded geometry, orientation, convergence, distorted-mesh, memory-budget,
  and cross-platform validation.

### Fixed

- Made memory calibration portable to Windows by using the Win32 process
  working-set API when the Unix-only `resource` module is unavailable.

### Scope

H(curl) support remains experimental and is limited to dedicated affine TriN1
and TetN1 APIs.  General `Basis`/`asm` integration, curved H(curl) mappings,
higher-order Nedelec elements, and solver policy are not included.

## 0.2.1

- Previous PyPI release.  This changelog begins with the consolidated 0.3.0
  release notes; older history remains available in the Git repository.
