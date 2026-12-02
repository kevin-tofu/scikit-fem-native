import numpy as np
import pytest
from scipy.sparse import bmat

from skfemntv import (
    Basis,
    ElementTriP1,
    MeshTri,
    SolidificationAssembler,
    SolidificationElementKernel,
    SolidificationMaterial,
)


@pytest.mark.parametrize("anisotropy_order", (4, 6))
def test_solidification_coupled_tangent_matches_directional_finite_difference(
    anisotropy_order: int,
) -> None:
    axis = np.linspace(0.0, 1.0, 4)
    basis = Basis(MeshTri.init_tensor(axis, axis), ElementTriP1(), intorder=4)
    assembler = SolidificationAssembler.from_basis(
        basis,
        SolidificationElementKernel(
            SolidificationMaterial(
                relaxation_time=0.8,
                interface_width=0.02,
                undercooling_amplitude=0.9,
                undercooling_sensitivity=10.0,
                equilibrium_temperature=1.0,
                latent_heat=0.4,
                volumetric_heat_capacity=1.2,
                thermal_conductivity=0.3,
                anisotropy_strength=0.025,
                anisotropy_order=anisotropy_order,
                crystal_orientation=0.13,
                anisotropy_regularization=1.0e-7,
                interface_noise_amplitude=0.15,
            )
        ),
    )
    rng = np.random.default_rng(412)
    phase = 0.45 + 0.2 * basis.doflocs[0] + rng.normal(scale=0.01, size=basis.N)
    temperature = -0.15 + 0.08 * basis.doflocs[1]
    previous_phase = phase - rng.normal(scale=0.015, size=basis.N)
    previous_temperature = temperature - 0.03
    phase_noise = rng.uniform(-0.5, 0.5, size=assembler.element_count)
    evaluation = assembler.evaluate(
        phase,
        temperature,
        previous_phase,
        previous_temperature,
        time_step=0.04,
        phase_noise=phase_noise,
    )
    tangent = bmat(
        (
            (evaluation.phase_phase_tangent, evaluation.phase_temperature_tangent),
            (evaluation.temperature_phase_tangent, evaluation.temperature_temperature_tangent),
        ),
        format="csr",
    )
    phase_direction = rng.normal(size=basis.N)
    temperature_direction = rng.normal(size=basis.N)
    direction = np.concatenate((phase_direction, temperature_direction))
    step = 1.0e-7

    def residual(phase_values: np.ndarray, temperature_values: np.ndarray) -> np.ndarray:
        value = assembler.evaluate(
            phase_values,
            temperature_values,
            previous_phase,
            previous_temperature,
            time_step=0.04,
            phase_noise=phase_noise,
        )
        return np.concatenate((value.phase_residual, value.temperature_residual))

    finite_difference = (
        residual(phase + step * phase_direction, temperature + step * temperature_direction)
        - residual(phase - step * phase_direction, temperature - step * temperature_direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        tangent @ direction, finite_difference, rtol=2.0e-6, atol=2.0e-8
    )


def test_solidification_material_rejects_nonconvex_anisotropy() -> None:
    with np.testing.assert_raises_regex(ValueError, "anisotropy_strength"):
        SolidificationMaterial(
            relaxation_time=1.0,
            interface_width=0.02,
            undercooling_amplitude=0.9,
            undercooling_sensitivity=10.0,
            equilibrium_temperature=1.0,
            latent_heat=0.4,
            volumetric_heat_capacity=1.2,
            thermal_conductivity=0.3,
            anisotropy_strength=1.0,
        )
