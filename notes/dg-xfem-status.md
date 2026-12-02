# DG and XFEM status

## DG

`ElementDG` creates cell-local scalar DOFs. `InteriorFacetBasis` and the
native interior-facet `BilinearForm` path support jump and normal-gradient
traces, including the terms needed for a scalar SIPG diffusion operator. The
runnable example writes the method directly with `jump`, `avg`, and
`normal_grad`:

```bash
PYTHONPATH=packages/skfem-native/python python \
  packages/skfem-native/examples/dg_sipg_poisson.py
```

It solves `-Delta(u) = 2 pi^2 sin(pi x) sin(pi y)` on the unit square with
homogeneous Dirichlet data imposed at boundary trace nodes. The reported L2
error decreases by about four when the mesh spacing is halved, as expected
for P1 elements. This is a scalar triangular P1 verification; the example does
not claim every element family or DG variant is supported.

## Shifted-Heaviside XFEM prototype

`ShiftedHeavisideCutBasis` adds the local enrichment

```text
N_i(x) (H(x) - H(x_i))
```

to scalar P1 triangular fields. It shares the level-set classification and
cut-volume quadrature with the CutFEM code, and passes its enriched tabulation
to the native cut-cell assemblers. The general basis remains limited to scalar
linear triangles and one Heaviside interface. An experimental vector wrapper
and four-function Mode-I crack-tip enrichment support the small-strain
benchmark below; they are not a general high-order XFEM implementation.

```bash
PYTHONPATH=packages/skfem-native/python python \
  packages/skfem-native/examples/xfem_shifted_heaviside.py
```

The example solves a reaction-diffusion problem whose exact field is one
inside a circular interface and two outside. It checks that the enriched
space reproduces the jump and that the cut-cell matrices solve it to assembly
precision. It also L2-projects a piecewise-quadratic field with a jump onto the
enriched space for mesh resolutions 8, 16, and 32. That projection study
checks approximation convergence separately from PDE-solver convergence; it
is not a crack propagation example.

The basis now exposes `interface_trace()` and the
`ShiftedHeavisideInterfacePair` assembles both one-sided traces into the shared
XFEM coefficient vector. `examples/xfem_nitsche_transmission.py` uses this API
for two materials with a prescribed nonzero jump and continuous normal flux.
Its L2 error and interface-jump error decrease under refinement, and the
assembled matrix remains symmetric to roundoff. This remains an experimental
scalar TriP1 implementation.

`examples/xfem_mode_i_crack.py` solves a fixed 2D plane-strain edge crack with
shifted-Heaviside and square-root tip enrichments. The crack crosses background
elements, and the imposed Williams displacement provides an analytic
displacement reference. A weighted stress fit recovers (K_I); both errors
decrease under the recorded refinement sequence. This is an elastic static
benchmark, not a plasticity or crack-growth implementation.

### Plasticity and XFEM literature

XFEM has been coupled with conventional von Mises plasticity,
damage-plasticity, strain-gradient plasticity, and crystal plasticity.
Relevant starting points include:

- E. Feulvarch, R. Lacroix, and H. Deschanels, “A 3D locking-free XFEM
  formulation for the von Mises elasto-plastic analysis of cracks,”
  *Computer Methods in Applied Mechanics and Engineering* 361 (2020), 112805.
  [DOI: 10.1016/j.cma.2019.112805](https://doi.org/10.1016/j.cma.2019.112805).
- H. Deng et al., “Determination of the plastic J integral of ductile material
  using the XFEM with only Heaviside function and variable-node elements,”
  *Engineering Fracture Mechanics* 310 (2024), 110524.
  [DOI: 10.1016/j.engfracmech.2024.110524](https://doi.org/10.1016/j.engfracmech.2024.110524).
- E. Martínez-Pañeda, “XFEM Modeling of Cracked Elastic-Plastic Solids,”
  chapter 11 in *XFEM* (2023),
  [DOI: 10.1002/9781118535875.ch11](https://doi.org/10.1002/9781118535875.ch11).

For implementation, first add a material-point J2 return map with a consistent
algorithmic tangent and history variables, then verify the nonlinear residual
and tangent by finite differences. Plastic crack-tip fields generally require
HRR or other plastic enrichment and a plastic J-integral/domain-integral check;
the elastic Williams enrichment above is not a plastic crack-tip solution.

## DG interface resistance

`examples/dg_interface_resistance.py` solves two layered materials with finite
thermal resistance. Bulk faces use SIPG; the material interface uses the
variational conductance term (R_c^{-1}[T][v]). The exact one-dimensional
resistance network supplies the bulk flux and temperature jump. The P1 DG
field is reproduced to roundoff. See
`tutorials/dg-interface-resistance/README.md` for the model and results.

## Verification

The DG, XFEM, and level-set geometry convergence checks are:

```bash
pytest -q tests/test_dg_sipg_example.py \
  tests/test_discontinuous_elements.py tests/test_interior_facet_basis.py \
  tests/test_xfem_shifted_heaviside.py \
  tests/test_xfem_nitsche_transmission.py \
  tests/test_xfem_mode_i.py tests/test_dg_interface_resistance.py \
  tests/test_levelset_geometry_reproduction.py
```

`examples/levelset_geometry_convergence.py` checks the sinusoidal level-set
shape used in the shape-derivative paper. It compares cut area with a closed
form and interface length with independent adaptive one-dimensional
quadrature.

The separate-field Nitsche transmission example and its mesh-refinement test
are in `examples/levelset_nitsche_transmission.py` and
`tests/test_levelset_nitsche_transmission.py`. It validates two-sided implicit
interface coupling with different diffusion coefficients. Its fields are
duplicated per subdomain, so this is a CutFEM-style transmission solve rather
than an XFEM solve; exposing shifted-Heaviside enrichment traces to interface
assembly is now covered by the distinct XFEM example above.

The paper reference and a staged future reproduction plan for level-set
topology optimisation live in `papers/levelset/`. The cited paper focuses on
unfitted shape differentiation and topology optimisation; the present trace
API is a prerequisite component, not a reproduction of its results.

The existing cut-cell implementation remains distinct from XFEM. CutFEM
integrates over level-set-clipped portions of background cells; the XFEM
prototype enriches the approximation space to represent a jump. Robust
ghost-penalty stabilization for arbitrarily small cut fractions remains a
separate CutFEM task.
