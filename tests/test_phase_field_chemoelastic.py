import numpy as np

from skfemntv import (
    CahnHilliardMaterial,
    CahnHilliardThermoelasticElementKernel,
    CahnHilliardThermoelasticMaterial,
    ChemoelasticElementKernel,
    ChemoelasticMaterial,
    DoubleWellPotential,
    IsotropicLinearElasticity,
)


def test_chemoelastic_residual_jacobian_matches_finite_difference() -> None:
    rng = np.random.default_rng(812)
    elements, quadrature, phase_nodes, displacement_nodes = 2, 4, 3, 5
    phase_shapes = rng.random((elements, quadrature, phase_nodes))
    phase_shapes /= phase_shapes.sum(axis=-1, keepdims=True)
    raw = rng.normal(size=(elements, quadrature, displacement_nodes, 3, 3))
    strain_shapes = 0.5 * (raw + raw.swapaxes(-1, -2))
    weights = rng.uniform(0.1, 0.8, size=(elements, quadrature))
    phase = rng.normal(scale=0.2, size=(elements, phase_nodes))
    displacement = rng.normal(scale=1.0e-3, size=(elements, displacement_nodes))
    material = ChemoelasticMaterial(
        IsotropicLinearElasticity(young_modulus=17.0, poisson_ratio=0.27),
        chemical_expansion=0.13,
        reference_phase=0.2,
    )
    kernel = ChemoelasticElementKernel(material)

    def residual(c: np.ndarray, u: np.ndarray) -> np.ndarray:
        value = kernel.integrate(phase_shapes, strain_shapes, weights, c, u)
        return np.concatenate(
            (value.displacement_residual.reshape(-1), value.chemical_potential_residual.reshape(-1))
        )

    base = kernel.integrate(phase_shapes, strain_shapes, weights, phase, displacement)
    direction_u = rng.normal(size=displacement.shape)
    direction_c = rng.normal(size=phase.shape)
    displacement_product = (
        np.einsum("eij,ej->ei", base.displacement_displacement_tangent, direction_u)
        + np.einsum("eij,ej->ei", base.displacement_phase_tangent, direction_c)
    )
    chemical_product = (
        np.einsum("eij,ej->ei", base.chemical_potential_displacement_tangent, direction_u)
        + np.einsum("eij,ej->ei", base.chemical_potential_phase_tangent, direction_c)
    )
    tangent_product = np.concatenate(
        (displacement_product.reshape(-1), chemical_product.reshape(-1))
    )
    step = 1.0e-7
    finite_difference = (
        residual(phase + step * direction_c, displacement + step * direction_u)
        - residual(phase - step * direction_c, displacement - step * direction_u)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent_product, finite_difference, rtol=2.0e-8, atol=2.0e-9)


def test_cahn_hilliard_thermoelastic_four_field_tangent_matches_finite_difference() -> None:
    rng = np.random.default_rng(912)
    elements, quadrature, scalar_nodes, displacement_nodes = 2, 4, 3, 5
    shape = rng.random((elements, quadrature, scalar_nodes))
    shape /= shape.sum(axis=-1, keepdims=True)
    gradients = rng.normal(size=(elements, quadrature, scalar_nodes, 3))
    raw_strains = rng.normal(size=(elements, quadrature, displacement_nodes, 3, 3))
    strains = 0.5 * (raw_strains + raw_strains.swapaxes(-1, -2))
    weights = rng.uniform(0.1, 0.8, size=(elements, quadrature))
    phase = rng.normal(scale=0.1, size=(elements, scalar_nodes))
    chemical_potential = rng.normal(scale=0.05, size=(elements, scalar_nodes))
    displacement = rng.normal(scale=1.0e-3, size=(elements, displacement_nodes))
    temperature = rng.normal(scale=0.2, size=(elements, scalar_nodes))
    previous_phase = rng.normal(scale=0.1, size=phase.shape)
    previous_displacement = rng.normal(scale=1.0e-3, size=displacement.shape)
    previous_temperature = rng.normal(scale=0.2, size=temperature.shape)
    kernel = CahnHilliardThermoelasticElementKernel(
        CahnHilliardThermoelasticMaterial(
            phase=CahnHilliardMaterial(
                mobility=0.07,
                gradient_energy=0.03,
                potential=DoubleWellPotential(barrier_height=0.8),
            ),
            elasticity=IsotropicLinearElasticity(young_modulus=13.0, poisson_ratio=0.24),
            chemical_expansion=0.08,
            thermal_expansion=0.012,
            reference_phase=0.15,
            reference_temperature=300.0,
            volumetric_heat_capacity=2.2,
            thermal_conductivity=0.9,
        )
    )

    def evaluate(c, mu, u, theta):
        return kernel.integrate(
            shape, gradients, strains, weights, c, mu, u, theta,
            previous_phase, previous_displacement, previous_temperature,
            time_step=0.17,
        )

    base = evaluate(phase, chemical_potential, displacement, temperature)
    directions = tuple(
        rng.normal(size=value.shape)
        for value in (phase, chemical_potential, displacement, temperature)
    )
    block_rows = (
        (
            base.phase_phase_tangent,
            base.phase_chemical_potential_tangent,
            base.phase_displacement_tangent,
            base.phase_temperature_tangent,
        ),
        (
            base.chemical_potential_phase_tangent,
            base.chemical_potential_chemical_potential_tangent,
            base.chemical_potential_displacement_tangent,
            base.chemical_potential_temperature_tangent,
        ),
        (
            base.displacement_phase_tangent,
            base.displacement_chemical_potential_tangent,
            base.displacement_displacement_tangent,
            base.displacement_temperature_tangent,
        ),
        (
            base.temperature_phase_tangent,
            base.temperature_chemical_potential_tangent,
            base.temperature_displacement_tangent,
            base.temperature_temperature_tangent,
        ),
    )
    tangent_product = tuple(
        sum(
            np.einsum("eij,ej->ei", matrix, direction, optimize=True)
            for matrix, direction in zip(row, directions, strict=True)
        )
        for row in block_rows
    )
    step = 1.0e-7
    plus = evaluate(*(value + step * direction for value, direction in zip(
        (phase, chemical_potential, displacement, temperature), directions, strict=True
    )))
    minus = evaluate(*(value - step * direction for value, direction in zip(
        (phase, chemical_potential, displacement, temperature), directions, strict=True
    )))
    finite_difference = tuple(
        (plus_value - minus_value) / (2.0 * step)
        for plus_value, minus_value in zip(
            (
                plus.phase_residual,
                plus.chemical_potential_residual,
                plus.displacement_residual,
                plus.temperature_residual,
            ),
            (
                minus.phase_residual,
                minus.chemical_potential_residual,
                minus.displacement_residual,
                minus.temperature_residual,
            ),
            strict=True,
        )
    )
    for tangent, difference in zip(tangent_product, finite_difference, strict=True):
        np.testing.assert_allclose(tangent, difference, rtol=4.0e-7, atol=5.0e-8)


def test_thermo_chemoelastic_forces_derive_from_one_free_energy() -> None:
    rng = np.random.default_rng(1441)
    elements, quadrature, scalar_nodes, displacement_nodes = 2, 3, 4, 5
    shapes = rng.random((elements, quadrature, scalar_nodes))
    shapes /= shapes.sum(axis=-1, keepdims=True)
    gradients = rng.normal(size=(elements, quadrature, scalar_nodes, 3))
    raw_strains = rng.normal(size=(elements, quadrature, displacement_nodes, 3, 3))
    strain_shapes = 0.5 * (raw_strains + raw_strains.swapaxes(-1, -2))
    weights = rng.uniform(0.1, 0.9, size=(elements, quadrature))
    phase = rng.normal(scale=0.2, size=(elements, scalar_nodes))
    displacement = rng.normal(scale=1.0e-3, size=(elements, displacement_nodes))
    temperature = rng.normal(scale=0.15, size=(elements, scalar_nodes))
    direction_phase = rng.normal(size=phase.shape)
    direction_displacement = rng.normal(size=displacement.shape)
    direction_temperature = rng.normal(size=temperature.shape)
    phase_material = CahnHilliardMaterial(
        mobility=0.1,
        gradient_energy=0.04,
        potential=DoubleWellPotential(barrier_height=0.9),
    )
    elasticity = IsotropicLinearElasticity(young_modulus=19.0, poisson_ratio=0.26)
    chemical_expansion = 0.07
    thermal_expansion = 0.011
    reference_phase = 0.22
    reference_temperature = 300.0
    heat_capacity = 2.4
    identity = np.eye(3)

    def free_energy(c, u, theta):
        point_c = np.einsum("eqn,en->eq", shapes, c, optimize=True)
        gradient_c = np.einsum("eqnd,en->eqd", gradients, c, optimize=True)
        point_theta = np.einsum("eqn,en->eq", shapes, theta, optimize=True)
        strain = np.einsum("eqnij,en->eqij", strain_shapes, u, optimize=True)
        eigenstrain = (
            chemical_expansion * (point_c - reference_phase)
            + thermal_expansion * point_theta
        )[..., None, None] * identity
        elastic_strain = strain - eigenstrain
        stress = elasticity.stress(elastic_strain)
        density = phase_material.potential.energy(point_c)
        density += 0.5 * phase_material.gradient_energy * np.sum(gradient_c**2, axis=-1)
        density += 0.5 * np.sum(elastic_strain * stress, axis=(-2, -1))
        density -= 0.5 * heat_capacity / reference_temperature * point_theta**2
        return float(np.sum(weights * density))

    point_c = np.einsum("eqn,en->eq", shapes, phase, optimize=True)
    gradient_c = np.einsum("eqnd,en->eqd", gradients, phase, optimize=True)
    point_theta = np.einsum("eqn,en->eq", shapes, temperature, optimize=True)
    strain = np.einsum("eqnij,en->eqij", strain_shapes, displacement, optimize=True)
    eigenstrain = (
        chemical_expansion * (point_c - reference_phase)
        + thermal_expansion * point_theta
    )[..., None, None] * identity
    stress = elasticity.stress(strain - eigenstrain)
    direction_point_c = np.einsum("eqn,en->eq", shapes, direction_phase, optimize=True)
    direction_gradient_c = np.einsum("eqnd,en->eqd", gradients, direction_phase, optimize=True)
    direction_point_theta = np.einsum("eqn,en->eq", shapes, direction_temperature, optimize=True)
    direction_strain = np.einsum("eqnij,en->eqij", strain_shapes, direction_displacement, optimize=True)
    analytic_derivative = np.sum(
        weights
        * (
            phase_material.potential.first_derivative(point_c) * direction_point_c
            + phase_material.gradient_energy * np.sum(gradient_c * direction_gradient_c, axis=-1)
            + np.sum(stress * direction_strain, axis=(-2, -1))
            - chemical_expansion * np.trace(stress, axis1=-2, axis2=-1) * direction_point_c
            - thermal_expansion * np.trace(stress, axis1=-2, axis2=-1) * direction_point_theta
            - heat_capacity / reference_temperature * point_theta * direction_point_theta
        )
    )
    step = 1.0e-7
    finite_difference = (
        free_energy(
            phase + step * direction_phase,
            displacement + step * direction_displacement,
            temperature + step * direction_temperature,
        )
        - free_energy(
            phase - step * direction_phase,
            displacement - step * direction_displacement,
            temperature - step * direction_temperature,
        )
    ) / (2.0 * step)
    np.testing.assert_allclose(analytic_derivative, finite_difference, rtol=2.0e-8, atol=2.0e-9)

