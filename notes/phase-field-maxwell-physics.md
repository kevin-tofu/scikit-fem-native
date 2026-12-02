# Phase-field and Maxwell physical kernels

## Ownership boundary

`skfemntv` owns constitutive data and element-local physical residuals and
tangents. It does not own boundary-condition policy, global nonlinear solve
policy, or multiphysics KKT assembly. The returned residual and tangent blocks
are numerical element contributions that an assembly layer can scatter into a
global system. `kktkit` remains responsible for field coupling and constrained
or staggered solves.

## Allen--Cahn

The scalar phase field uses the free energy

\[
F[\phi]=\int_\Omega\left[
\frac{W}{4}(\phi^2-1)^2+\frac{\kappa}{2}|\nabla\phi|^2
\right]d\Omega.
\]

With mobility \(M>0\), backward Euler gives

\[
R_\phi(v)=\int_\Omega\left[
\frac{\phi-\phi_n}{\Delta t}v
+M\kappa\nabla\phi\cdot\nabla v
+MW\phi(\phi^2-1)v
\right]d\Omega=0.
\]

`AllenCahnElementKernel` returns this residual and its consistent Newton
tangent. The tangent is checked against a centered directional finite
difference in `tests/test_phase_field_physics.py`.

## Cahn--Hilliard

The mixed fields are phase \(\phi\) and chemical potential \(\mu\):

\[
\partial_t\phi=\nabla\cdot(M\nabla\mu),\qquad
\mu=W\phi(\phi^2-1)-\kappa\Delta\phi.
\]

The weak residual blocks are

\[
R_\phi(v)=\int_\Omega\left[
\frac{\phi-\phi_n}{\Delta t}v+M\nabla\mu\cdot\nabla v
\right]d\Omega,
\]

\[
R_\mu(w)=\int_\Omega\left[
\mu w-W\phi(\phi^2-1)w-\kappa\nabla\phi\cdot\nabla w
\right]d\Omega.
\]

`CahnHilliardElementKernel` returns both residuals and all four Jacobian blocks
(`phi/phi`, `phi/mu`, `mu/phi`, `mu/mu`). The phase equation conserves the
constant test mode for a closed domain; boundary fluxes are supplied by the
application. `AllenCahnAssembler` and `CahnHilliardAssembler` scatter these
local values into global sparse residuals and Jacobians. Their
`ScalarFieldAssemblyGeometry.from_basis` adapter accepts scalar H1 bases from
both scikit-fem and skfemntv. Multi-element global finite-difference tests cover
the Allen--Cahn tangent and all four Cahn--Hilliard blocks.

`ScalarBoundaryFluxGeometry` assembles prescribed inward phase fluxes from a
scalar facet basis. The Cahn--Hilliard phase residual subtracts this integrated
inflow load, so positive inward flux increases integrated phase. The public
`kktkit.solve_cahn_hilliard_transient` advances a strictly increasing time grid,
accepts an optional initial chemical potential and one flux value per interval,
and returns accepted field histories with every Newton result. A failed step
is reported without adding an unaccepted state to the histories.

For Allen--Cahn, `AllenCahnElementKernel.free_energy` evaluates bulk plus
gradient energy per element, and `AllenCahnAssembler.total_free_energy`
integrates it over the mesh. `kktkit.solve_allen_cahn_transient` advances the
single-field equation using the same time-grid/Newton options and records energy
at each accepted state. The example
`packages/kktkit/tutorials/allen_cahn_transient.py` checks that energy does not
increase for its chosen time-step regime.

## Maxwell

The existing H(curl) basis and CSR assemblers provide the discrete Nédélec
spaces. `MaxwellMaterial` describes SI-unit permeability, background
permittivity, conductivity, and optional Lorentz dispersion.
`MaxwellMaterialField` assigns those materials to mesh elements by integer
material IDs, so interfaces coincide with element boundaries. Its coefficient
fields have shape `(elements, 1)` and broadcast over quadrature points in both
native and generic weak-form assembly. For the
\(e^{-i\omega t}\) convention, the electric-field operator is

\[
\nabla\times(\mu^{-1}\nabla\times E)
-\omega^2\epsilon(\omega)E-i\omega\sigma E=F,
\qquad
\epsilon(\omega)=\epsilon_\infty+
\sum_j\frac{\Delta\epsilon_j\,\omega_j^2}
{\omega_j^2-\omega^2-i\gamma_j\omega}.
\]

The resulting matrix is complex, \(A=K+iC\). It is represented without
complex-valued solver storage by separating \(E=E_r+iE_i\) and assembling

\[
\begin{bmatrix}K&-C\\C&K\end{bmatrix}
\begin{bmatrix}E_r\\E_i\end{bmatrix}
=
\begin{bmatrix}F_r\\F_i\end{bmatrix}.
\]

`time_harmonic_maxwell_doubled_weak_forms` returns the two real element forms
for assembling \(K\) and \(C\) with either backend. kktkit owns the generic
cross-field blocks and applies PEC constraints independently to both real
fields. The old single real weak-form API remains for lossless materials and
raises if a nonzero conductive/dispersive term would otherwise be discarded.

`tests/test_maxwell_material.py` compares lossless and lossy real operators
assembled through the public form API with the native TetN1 matrices, including
the edge-DOF permutation for the scikit-fem reference. The kktkit tutorial
checks both the existing triangular lossless case and a tetrahedral conductive,
Lorentz-dispersive case using the doubled real KKT system and separate PEC
constraints on both fields.

The lossless manufactured unit-square field is

\[
E=(\sin(\pi y),\sin(\pi x)),\qquad
f=(\pi^2/\mu-\omega^2\epsilon)E.
\]

Its tangential trace vanishes on the entire boundary, and
\(\nabla\times\nabla\times E=\pi^2E\). The verification records electric-field
and curl errors, free-equation residuals, PEC DOFs, and H(curl) convergence
rates. For subdivisions \(4,8,16\), the measured rates are approximately
\(0.979,0.995\), consistent with first-order N1 convergence.

The tetrahedral verification uses \(E=(0,\sin(\pi x)\sin(\pi z),0)\) on the
unit cube, with zero tangential trace and
\(\nabla\times\nabla\times E=2\pi^2E\). Its analytic source is formed from
both coefficients of the doubled operator. The refinement study checks the
real/imaginary field and curl errors, free-equation residual, PEC enforcement,
and observed H(curl) rates.

A second tetrahedral check applies a real unit modal load instead. The analytic
response is \(1/(a+ib)\), where
\(a=2\pi^2/\mu-\omega^2\operatorname{Re}\epsilon(\omega)\) and
\(b=-\omega^2\operatorname{Im}\epsilon(\omega)-\omega\sigma\). At the Lorentz
resonance used by the example, this produces a clear nonzero phase lag. The
test compares the numerically recovered modal amplitude and phase with this
complex scalar response as the tetrahedral mesh is refined.

`verify_maxwell_tetrahedral_frequency_response` repeats the real-drive check
from \(\omega=1\) through the Lorentz resonance at \(\omega=3\) to
\(\omega=5\). It retains coarse and fine mesh records for every frequency and
checks both the response curve and agreement with the analytic modal amplitude
and phase.

`verify_maxwell_two_layer_transmission` checks a conforming tetrahedral mesh
with a planar interface between a conductive nondispersive material and a
conductive Lorentz-dispersive material. The mode
\(E_y=u(x)\sin(\pi z)\) reduces to a one-dimensional layered Helmholtz
problem. Fresnel reflection and transmission coefficients provide exact
complex boundary traces; kktkit solves the two real fields with those traces,
then compares the fitted numerical scattering coefficients and field with the
analytic solution over successive refinements. In each layer,
\(k_j^2=\omega^2\mu_j\epsilon_j(\omega)+i\omega\mu_j\sigma_j-\pi^2\)
and \(Y_j=k_j/\mu_j\); the interface coefficients are
\(r=e^{2ik_1a}(Y_1-Y_2)/(Y_1+Y_2)\) and
\(t=e^{ik_1a}2Y_1/(Y_1+Y_2)\).

`verify_maxwell_two_layer_open_scattering` runs the same layered waveguide as
an open scattering problem. It keeps PEC conditions on the lateral walls,
applies first-order outgoing impedance conditions at both x ends, and drives
only the left end with the incoming TE mode. The end-face term is the
tangential trace form \(-iY_j E_t\cdot v_t\); the incident wave contributes
the corresponding left-face right-hand side. Reflection and transmission are
then recovered from the computed field and compared with the same Fresnel
solution. `TetN1FacetAssembler` provides native Nedelec tangential trace mass
and load assembly for these boundary terms; tests compare both operators with
scikit-fem after explicitly mapping edge DOFs. The tutorial runs both the
trace-prescribed check above and this open-boundary check.

The open-scattering record also checks the time-average power balance. With a
common modal normalization factor omitted, the discrete check is
\(P_{\rm in}+P_{\rm cross}=P_{\rm refl}+P_{\rm trans}+P_{\rm abs}\).
The cross term is retained because the incident region is lossy and its
complex admittance makes forward/backward modal interference contribute to
the net boundary flux. Absorbed power is integrated from the assembled field
using \(\omega\sigma+\omega^2\operatorname{Im}\epsilon(\omega)\), matching
the negative imaginary mass coefficient in the doubled-real Maxwell operator.
The relative balance defect drops from about 34% to 3.2% over subdivisions
2, 4, and 8; the finest mesh is below the 5% verification threshold.

`verify_maxwell_two_layer_lossless_scattering` uses the same open-boundary
problem with two lossless materials. It independently checks that the
reflected and transmitted power fractions approach \(R+T=1\), with zero
volume absorption. This isolates the impedance/source signs and power
normalization from the conductivity and dispersive-loss terms.

## Limits of this increment

The example `packages/kktkit/tutorials/cahn_hilliard_coupled_newton.py`
assembles a multi-element triangular mesh and advances four closed-domain
backward-Euler steps through the reusable kktkit transient API. It checks
integrated phase conservation after every step, then applies a constant inward
flux on one boundary and checks the resulting integrated mass gain. The
Allen--Cahn example separately checks free-energy decay. Physical kernels,
energy integration, and boundary quadrature stay in skfemntv; time stepping
and Newton solve policy stay in kktkit.
