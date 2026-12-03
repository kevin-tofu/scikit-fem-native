# Level-set geometry and CutFEM quadrature

This first tutorial checks the geometry integration used by the unfitted
finite-element examples. A curved interface crosses a fixed triangular mesh;
the mesh is not conformed to the interface.

The level set is

\[
  \phi(x,y)=x-0.1\sin\!\left(\frac{\pi y}{3}\right),
\]

and the negative region is \(0\le x<0.1\sin(\pi y/3)\) on the unit square.
Its exact area is \(0.15/\pi\). The zero contour's arc length is evaluated
independently by high-accuracy one-dimensional quadrature. The example
compares both quantities as the triangular mesh is refined.

From the repository root, run:

```bash
PYTHONPATH=packages/skfem-native/python python \
  packages/skfem-native/examples/levelset_geometry_convergence.py \
  --output-dir packages/skfem-native/tutorial-output/levelset
```

The command prints the area and interface-length errors and writes:

- `tutorial-output/levelset/levelset-region.png`: the implicit subdomain and zero contour.
- `tutorial-output/levelset/geometry-convergence.png`: geometry errors versus mesh size.
- `tutorial-output/levelset/geometry-convergence.csv`: raw values for both plots.

![The negative level-set region and implicit interface](../../tutorial-output/levelset/levelset-region.png)

![Cut-volume and interface-length convergence](../../tutorial-output/levelset/geometry-convergence.png)

This verifies level-set classification, cut-volume quadrature, and interface
quadrature on the selected Tri3 meshes. It is a geometry verification case;
it does not claim to reproduce shape optimization or a physical level-set
evolution. The next XFEM tutorial uses the same implicit-geometry foundation
for a fixed Mode I crack.
