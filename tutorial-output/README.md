# Preserved tutorial output

Generated outputs retained from the optimizer's former vendored copy. They are
kept with the skfem-native source and can be regenerated from the corresponding
examples:

```bash
PYTHONPATH=python python examples/dg_interface_resistance.py \
  --resolutions 4 8 16 32 \
  --output-dir tutorial-output/dg-interface-resistance

PYTHONPATH=python python examples/levelset_geometry_convergence.py \
  --output-dir tutorial-output/levelset
```

The DG folder contains the plot, raw CSV, and VTU field. The level-set folder
contains the geometry plot and convergence data.
