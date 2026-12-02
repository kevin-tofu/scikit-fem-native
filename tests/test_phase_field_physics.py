import numpy as np
import pytest
import skfem

import skfemntv


def _element_inputs():
    rng = np.random.default_rng(1502)
    elements, quadrature, nodes, dimension = 2, 4, 3, 2
    shape = rng.uniform(0.1, 1.0, size=(elements, quadrature, nodes))
    shape /= np.sum(shape, axis=-1, keepdims=True)
    gradients = rng.normal(size=(elements, quadrature, nodes, dimension))
    gradients -= np.mean(gradients, axis=2, keepdims=True)
    weights = rng.uniform(0.1, 0.5, size=(elements, quadrature))
    return rng, shape, gradients, weights


def test_double_well_derivatives_match_finite_difference():
    potential = skfemntv.DoubleWellPotential(barrier_height=2.3)
    phase = np.asarray((-0.7, 0.2, 1.3))
    step = 1.0e-6
    energy_difference = (
        potential.energy(phase + step) - potential.energy(phase - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        energy_difference, potential.first_derivative(phase), rtol=1.0e-9
    )
    derivative_difference = (
        potential.first_derivative(phase + step)
        - potential.first_derivative(phase - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        derivative_difference, potential.second_derivative(phase), rtol=1.0e-9
    )


def test_allen_cahn_tangent_matches_residual_directional_difference():
    rng, shape, gradients, weights = _element_inputs()
    phase = rng.normal(size=(shape.shape[0], shape.shape[2]))
    previous = rng.normal(size=phase.shape)
    direction = rng.normal(size=phase.shape)
    kernel = skfemntv.AllenCahnElementKernel(
        skfemntv.AllenCahnMaterial(
            mobility=0.7,
            gradient_energy=0.3,
            potential=skfemntv.DoubleWellPotential(1.4),
        )
    )
    response = kernel.integrate(
        shape, gradients, weights, phase, previous, time_step=0.12
    )
    step = 1.0e-6
    plus = kernel.integrate(
        shape, gradients, weights, phase + step * direction, previous,
        time_step=0.12,
    )
    minus = kernel.integrate(
        shape, gradients, weights, phase - step * direction, previous,
        time_step=0.12,
    )
    finite_difference = (plus.residual - minus.residual) / (2.0 * step)
    tangent_action = np.einsum("eij,ej->ei", response.tangent, direction)
    np.testing.assert_allclose(
        tangent_action, finite_difference, rtol=1.0e-8, atol=1.0e-9
    )


def test_cahn_hilliard_block_tangent_matches_coupled_residual_difference():
    rng, shape, gradients, weights = _element_inputs()
    phase = rng.normal(size=(shape.shape[0], shape.shape[2]))
    chemical_potential = rng.normal(size=phase.shape)
    previous_phase = rng.normal(size=phase.shape)
    phase_direction = rng.normal(size=phase.shape)
    potential_direction = rng.normal(size=phase.shape)
    kernel = skfemntv.CahnHilliardElementKernel(
        skfemntv.CahnHilliardMaterial(
            mobility=0.8,
            gradient_energy=0.25,
            potential=skfemntv.DoubleWellPotential(1.7),
        )
    )
    response = kernel.integrate(
        shape,
        gradients,
        weights,
        phase,
        chemical_potential,
        previous_phase,
        time_step=0.2,
    )
    step = 1.0e-6
    plus = kernel.integrate(
        shape, gradients, weights,
        phase + step * phase_direction,
        chemical_potential + step * potential_direction,
        previous_phase,
        time_step=0.2,
    )
    minus = kernel.integrate(
        shape, gradients, weights,
        phase - step * phase_direction,
        chemical_potential - step * potential_direction,
        previous_phase,
        time_step=0.2,
    )
    phase_fd = (plus.phase_residual - minus.phase_residual) / (2.0 * step)
    potential_fd = (
        plus.chemical_potential_residual - minus.chemical_potential_residual
    ) / (2.0 * step)
    phase_action = (
        np.einsum("eij,ej->ei", response.phase_phase_tangent, phase_direction)
        + np.einsum(
            "eij,ej->ei",
            response.phase_chemical_potential_tangent,
            potential_direction,
        )
    )
    potential_action = (
        np.einsum(
            "eij,ej->ei", response.chemical_potential_phase_tangent, phase_direction
        )
        + np.einsum(
            "eij,ej->ei",
            response.chemical_potential_chemical_potential_tangent,
            potential_direction,
        )
    )
    np.testing.assert_allclose(phase_action, phase_fd, rtol=1.0e-8, atol=1.0e-9)
    np.testing.assert_allclose(
        potential_action, potential_fd, rtol=1.0e-8, atol=1.0e-9
    )


def test_cahn_hilliard_phase_equation_preserves_constant_test_mode():
    _, shape, gradients, weights = _element_inputs()
    phase = np.full((shape.shape[0], shape.shape[2]), 0.2)
    previous = np.full_like(phase, -0.1)
    chemical_potential = np.full_like(phase, 0.4)
    response = skfemntv.CahnHilliardElementKernel(
        skfemntv.CahnHilliardMaterial(1.0, 0.5)
    ).integrate(
        shape, gradients, weights, phase, chemical_potential, previous,
        time_step=0.3,
    )
    expected = np.sum(weights) * (0.2 - (-0.1)) / 0.3
    np.testing.assert_allclose(np.sum(response.phase_residual), expected, atol=1.0e-13)


def test_phase_field_materials_reject_nonphysical_coefficients():
    with pytest.raises(ValueError, match="mobility"):
        skfemntv.AllenCahnMaterial(0.0, 1.0)
    with pytest.raises(ValueError, match="gradient_energy"):
        skfemntv.CahnHilliardMaterial(1.0, -1.0)


def _global_scalar_basis():
    axis = np.linspace(0.0, 1.0, 3)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    return skfemntv.Basis(mesh, skfemntv.ElementTriP1(), intorder=4)


def test_global_phase_assembly_matches_scikit_fem_scalar_basis_data():
    axis = np.linspace(0.0, 1.0, 3)
    native_mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    reference_mesh = skfem.MeshTri(native_mesh.p.copy(), native_mesh.t.copy())
    native_basis = skfemntv.Basis(
        native_mesh, skfemntv.ElementTriP1(), intorder=4
    )
    reference_basis = skfem.Basis(
        reference_mesh, skfem.ElementTriP1(), intorder=4
    )
    native_geometry = skfemntv.ScalarFieldAssemblyGeometry.from_basis(native_basis)
    reference_geometry = skfemntv.ScalarFieldAssemblyGeometry.from_basis(
        reference_basis
    )
    np.testing.assert_array_equal(
        native_geometry.element_dofs, reference_geometry.element_dofs
    )
    kernel = skfemntv.AllenCahnElementKernel(
        skfemntv.AllenCahnMaterial(0.6, 0.2)
    )
    native_assembler = skfemntv.AllenCahnAssembler(native_geometry, kernel)
    reference_assembler = skfemntv.AllenCahnAssembler(reference_geometry, kernel)
    phase = np.linspace(-0.2, 0.4, native_basis.N)
    previous = np.linspace(0.1, -0.1, native_basis.N)
    native_result = native_assembler.evaluate(phase, previous, time_step=0.05)
    reference_result = reference_assembler.evaluate(phase, previous, time_step=0.05)
    np.testing.assert_allclose(native_result.residual, reference_result.residual)
    np.testing.assert_allclose(
        native_result.tangent.toarray(), reference_result.tangent.toarray()
    )


def test_global_allen_cahn_assembly_tangent_matches_directional_difference():
    basis = _global_scalar_basis()
    assert basis.nelems > 1
    assert basis.N < basis.nelems * basis.element_dofs.shape[0]
    rng = np.random.default_rng(198)
    phase = rng.normal(scale=0.2, size=basis.N)
    previous = rng.normal(scale=0.2, size=basis.N)
    direction = rng.normal(size=basis.N)
    assembler = skfemntv.AllenCahnAssembler.from_basis(
        basis,
        skfemntv.AllenCahnElementKernel(
            skfemntv.AllenCahnMaterial(0.7, 0.3, skfemntv.DoubleWellPotential(1.4))
        ),
    )
    response = assembler.evaluate(phase, previous, time_step=0.12)
    step = 1.0e-6
    plus = assembler.evaluate(phase + step * direction, previous, time_step=0.12)
    minus = assembler.evaluate(phase - step * direction, previous, time_step=0.12)
    finite_difference = (plus.residual - minus.residual) / (2.0 * step)
    np.testing.assert_allclose(
        response.tangent @ direction,
        finite_difference,
        rtol=2.0e-8,
        atol=2.0e-9,
    )


def test_global_cahn_hilliard_blocks_match_directional_difference_and_conserve():
    basis = _global_scalar_basis()
    assert basis.nelems > 1
    assert basis.N < basis.nelems * basis.element_dofs.shape[0]
    rng = np.random.default_rng(195)
    phase = rng.normal(scale=0.2, size=basis.N)
    chemical_potential = rng.normal(scale=0.2, size=basis.N)
    previous = rng.normal(scale=0.2, size=basis.N)
    phase_direction = rng.normal(size=basis.N)
    potential_direction = rng.normal(size=basis.N)
    assembler = skfemntv.CahnHilliardAssembler.from_basis(
        basis,
        skfemntv.CahnHilliardElementKernel(
            skfemntv.CahnHilliardMaterial(
                0.8, 0.25, skfemntv.DoubleWellPotential(1.7)
            )
        ),
    )
    response = assembler.evaluate(
        phase, chemical_potential, previous, time_step=0.2
    )
    step = 1.0e-6
    plus = assembler.evaluate(
        phase + step * phase_direction,
        chemical_potential + step * potential_direction,
        previous,
        time_step=0.2,
    )
    minus = assembler.evaluate(
        phase - step * phase_direction,
        chemical_potential - step * potential_direction,
        previous,
        time_step=0.2,
    )
    phase_fd = (plus.phase_residual - minus.phase_residual) / (2.0 * step)
    chemical_fd = (
        plus.chemical_potential_residual - minus.chemical_potential_residual
    ) / (2.0 * step)
    phase_action = (
        response.phase_phase_tangent @ phase_direction
        + response.phase_chemical_potential_tangent @ potential_direction
    )
    chemical_action = (
        response.chemical_potential_phase_tangent @ phase_direction
        + response.chemical_potential_chemical_potential_tangent
        @ potential_direction
    )
    np.testing.assert_allclose(phase_action, phase_fd, rtol=2.0e-8, atol=2.0e-9)
    np.testing.assert_allclose(
        chemical_action, chemical_fd, rtol=2.0e-8, atol=2.0e-9
    )

    local_constant_test = np.einsum(
        "eqn,eq->en", basis.tabulated_shape, basis.dx, optimize=True
    )
    global_constant_test = np.zeros(basis.N)
    np.add.at(
        global_constant_test,
        basis.element_dofs.T.reshape(-1),
        local_constant_test.reshape(-1),
    )
    expected_mass_rate = global_constant_test @ (phase - previous) / 0.2
    np.testing.assert_allclose(
        np.ones(basis.N) @ response.phase_residual,
        expected_mass_rate,
        atol=2.0e-13,
    )


def test_phase_boundary_flux_geometry_matches_both_facet_basis_backends():
    axis = np.linspace(0.0, 1.0, 3)
    native_mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    reference_mesh = skfem.MeshTri(native_mesh.p.copy(), native_mesh.t.copy())
    native_facets = native_mesh.boundary_facets()
    right_native_facets = native_facets[
        np.all(
            np.isclose(
                native_mesh.p[0, native_mesh.facets[:, native_facets]], 1.0
            ),
            axis=0,
        )
    ]
    reference_facets = reference_mesh.boundary_facets()
    right_reference_facets = reference_facets[
        np.all(
            np.isclose(
                reference_mesh.p[0, reference_mesh.facets[:, reference_facets]], 1.0
            ),
            axis=0,
        )
    ]
    native_basis = skfemntv.FacetBasis(
        native_mesh, skfemntv.ElementTriP1(), facets=right_native_facets
    )
    reference_basis = skfem.FacetBasis(
        reference_mesh, skfem.ElementTriP1(), facets=right_reference_facets
    )
    native_geometry = skfemntv.ScalarBoundaryFluxGeometry.from_basis(native_basis)
    reference_geometry = skfemntv.ScalarBoundaryFluxGeometry.from_basis(
        reference_basis
    )
    native_load = native_geometry.assemble_flux_into_domain(0.3)
    reference_load = reference_geometry.assemble_flux_into_domain(0.3)
    np.testing.assert_allclose(native_load, reference_load, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(native_load), 0.3, atol=1.0e-14)


def test_allen_cahn_assembler_integrates_free_energy_for_constant_phase():
    basis = _global_scalar_basis()
    barrier_height = 1.3
    phase_value = 0.35
    assembler = skfemntv.AllenCahnAssembler.from_basis(
        basis,
        skfemntv.AllenCahnElementKernel(
            skfemntv.AllenCahnMaterial(
                mobility=0.6,
                gradient_energy=0.25,
                potential=skfemntv.DoubleWellPotential(barrier_height),
            )
        ),
    )
    domain_area = float(np.sum(basis.dx))
    expected = (
        domain_area
        * 0.25
        * barrier_height
        * (phase_value**2 - 1.0) ** 2
    )
    assert assembler.total_free_energy(np.full(basis.N, phase_value)) == pytest.approx(
        expected
    )
