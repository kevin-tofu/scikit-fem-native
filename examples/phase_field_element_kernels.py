"""Evaluate local Allen--Cahn and mixed Cahn--Hilliard element systems."""

import numpy as np

import skfemntv


shape = np.asarray([[[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]])
gradients = np.asarray([[[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]]])
weights = np.asarray([[0.5]])
phase = np.asarray([[0.2, -0.1, 0.4]])
previous_phase = np.asarray([[0.0, 0.0, 0.0]])
chemical_potential = np.asarray([[0.3, -0.2, 0.1]])

allen_cahn = skfemntv.AllenCahnElementKernel(
    skfemntv.AllenCahnMaterial(
        mobility=1.0,
        gradient_energy=0.02,
        potential=skfemntv.DoubleWellPotential(barrier_height=1.0),
    )
).integrate(
    shape, gradients, weights, phase, previous_phase, time_step=0.1
)
cahn_hilliard = skfemntv.CahnHilliardElementKernel(
    skfemntv.CahnHilliardMaterial(
        mobility=1.0,
        gradient_energy=0.02,
        potential=skfemntv.DoubleWellPotential(barrier_height=1.0),
    )
).integrate(
    shape,
    gradients,
    weights,
    phase,
    chemical_potential,
    previous_phase,
    time_step=0.1,
)

assert allen_cahn.residual.shape == (1, 3)
assert allen_cahn.tangent.shape == (1, 3, 3)
assert cahn_hilliard.phase_residual.shape == (1, 3)
assert cahn_hilliard.phase_chemical_potential_tangent.shape == (1, 3, 3)
print(
    "Allen-Cahn local residual/tangent:",
    allen_cahn.residual.shape,
    allen_cahn.tangent.shape,
)
print(
    "Cahn-Hilliard phase/chemical-potential residuals:",
    cahn_hilliard.phase_residual.shape,
    cahn_hilliard.chemical_potential_residual.shape,
)
