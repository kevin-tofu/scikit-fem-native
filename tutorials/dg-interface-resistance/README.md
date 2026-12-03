# Steady DG heat conduction with interface resistance

This example solves a two-layer steady conduction problem on the unit square.
The lower and upper materials have conductivities (k_-=2) and (k_+=5).
Temperatures are fixed at 1 on the bottom and 0 on the top; the vertical
boundaries are insulated. A finite thermal resistance (R_c=0.15) is assigned
to the horizontal interface at (y=0.5).

The normal heat flux is continuous and the temperature has the prescribed
resistance jump:

$$
q=\frac{T_b-T_t}
{h_-/k_-+R_c+h_+/k_+}=2,
\qquad T_- - T_+=R_cq=0.3.
$$

The exact interface temperatures are (T_-=0.5) and (T_+=0.2). Within each
layer the exact solution is linear in (y). These values provide independent
checks of the computed bulk fluxes and interface traces.

The DG bilinear form combines volume diffusion with symmetric interior penalty
terms on faces inside each material. At the material interface, those
perfect-contact terms are replaced by the finite-conductance energy term

$$
\int_{\Gamma_c}\frac{1}{R_c}[T][v] \, d\Gamma,
\qquad [T]=T_- - T_+.
$$

The interface law follows from this term and the two-sided bulk energy. The
benchmark uses a mesh-aligned material interface so its facet traces can be
identified exactly; no mesh-conforming continuity is imposed across it.

## Results

The P1 DG solution reproduces the piecewise-linear analytic field to roundoff.
For resolutions 4, 8, and 16, relative temperature (L^2) errors are below
\(1.5\times10^{-13}\); both recovered fluxes equal 2 and the temperature jump
equals 0.3 to numerical precision.

![Temperature field and finite-resistance interface](../../tutorial-output/dg-interface-resistance/dg-interface-resistance.png)

Raw values are in [`tutorial-output/dg-interface-resistance/dg-interface-resistance.csv`](../../tutorial-output/dg-interface-resistance/dg-interface-resistance.csv).
The VTU output stores a cell-local temperature visualization with duplicated
vertices, preserving jumps between adjacent DG cells.

## Run

From the repository root:

```bash
MPLCONFIGDIR=/tmp/matplotlib PYENV_VERSION=scikit-rom \
PYTHONPATH=packages/skfem-native/python \
python packages/skfem-native/examples/dg_interface_resistance.py \
  --resolutions 4 8 16 32 \
  --output-dir packages/skfem-native/tutorial-output/dg-interface-resistance
```
