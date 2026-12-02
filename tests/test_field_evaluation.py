from __future__ import annotations

import numpy as np
import pytest

from skfemntv import (
    AffineTemperatureConductivity,
    ScalarFieldEvaluation,
    evaluate_scalar_field,
    evaluate_thermal_flux,
    evaluate_vector_field,
    evaluate_vector_dof_field,
)


def test_scalar_gradient_and_affine_temperature_heat_flux() -> None:
    shape = np.full((1, 1, 3), 1.0 / 3.0)
    gradients = np.asarray([[[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]]])
    coordinates = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    temperature = 5.0 + 2.0 * coordinates[:, 0] - 3.0 * coordinates[:, 1]

    field = evaluate_scalar_field(shape, gradients, temperature[None, :])
    flux = evaluate_thermal_flux(
        field,
        AffineTemperatureConductivity(4.0, 14.0 / 3.0, 0.1),
    )

    np.testing.assert_allclose(field.values, [[14.0 / 3.0]])
    np.testing.assert_allclose(field.gradients, [[[2.0, -3.0]]])
    np.testing.assert_allclose(flux.conductivity, [[4.0]])
    np.testing.assert_allclose(flux.heat_flux, [[[-8.0, 12.0]]])


def test_vector_gradient_and_small_strain_convention() -> None:
    shape = np.full((1, 1, 3), 1.0 / 3.0)
    gradients = np.asarray([[[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]]])
    coordinates = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    expected_gradient = np.asarray(((1.0, 2.0), (-2.0, 4.0)))
    values = (coordinates @ expected_gradient.T)[None, :, :]

    field = evaluate_vector_field(shape, gradients, values)

    np.testing.assert_allclose(field.gradients[0, 0], expected_gradient)
    np.testing.assert_allclose(
        field.small_strain[0, 0],
        0.5 * (expected_gradient + expected_gradient.T),
    )
    np.testing.assert_allclose(
        field.deformation_gradient[0, 0], np.eye(2) + expected_gradient
    )


def test_flux_rejects_nonpositive_constant_conductivity() -> None:
    field = ScalarFieldEvaluation(np.asarray([[0.0]]), np.asarray([[[1.0, 0.0]]]))
    try:
        evaluate_thermal_flux(field, 0.0)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("nonpositive conductivity should fail")


_NATIVE_H1_ELEMENTS = (
    "ElementTriP0",
    "ElementTriP1",
    "ElementTriP2",
    "ElementQuad0",
    "ElementQuad1",
    "ElementQuad2",
    "ElementQuad8",
    "ElementTetP0",
    "ElementTetP1",
    "ElementTetP2",
    "ElementWedge1",
    "ElementPyramid1",
    "ElementHex0",
    "ElementHex1",
    "ElementHex2",
    "ElementHex20",
)


def _native_h1_basis(element_name: str):
    import skfemntv

    if element_name.startswith("ElementTri"):
        mesh = skfemntv.MeshTri()
        if element_name == "ElementTriP2":
            mesh = skfemntv.MeshTri2.from_mesh(mesh)
    elif element_name.startswith("ElementQuad"):
        mesh = skfemntv.MeshQuad()
        if element_name == "ElementQuad2":
            mesh = skfemntv.MeshQuad2.from_mesh(mesh)
        elif element_name == "ElementQuad8":
            mesh = skfemntv.MeshQuad8.from_mesh(mesh)
    elif element_name.startswith("ElementTet"):
        mesh = skfemntv.MeshTet()
        if element_name == "ElementTetP2":
            mesh = skfemntv.MeshTet2.from_mesh(mesh)
    elif element_name == "ElementWedge1":
        mesh = skfemntv.MeshWedge1()
    elif element_name == "ElementPyramid1":
        mesh = skfemntv.MeshPyramid1()
    else:
        mesh = skfemntv.MeshHex()
        if element_name == "ElementHex2":
            mesh = skfemntv.MeshHex2.from_mesh(mesh)
        elif element_name == "ElementHex20":
            mesh = skfemntv.MeshHex20.from_mesh(mesh)

    element = getattr(skfemntv, element_name)()
    dimension = mesh.dim()
    scalar_basis = skfemntv.Basis(mesh, element, intorder=5)
    vector_basis = skfemntv.Basis(
        mesh, skfemntv.ElementVector(element, dim=dimension), intorder=5
    )
    return scalar_basis, vector_basis, dimension


@pytest.mark.parametrize("element_name", _NATIVE_H1_ELEMENTS)
def test_native_h1_elements_recover_exact_affine_scalar_and_vector_fields(
    element_name: str,
) -> None:
    """Exercise every native scalar H1 family through field recovery.

    P0 can represent constants only, so it is checked with a constant field;
    all other listed elements recover the same nontrivial affine fields.
    """
    scalar_basis, vector_basis, dimension = _native_h1_basis(element_name)
    piecewise_constant = element_name.endswith("P0") or element_name.endswith("0")
    scalar_gradient = np.asarray((2.0, -3.0, 0.5)[:dimension])
    displacement_gradient = np.asarray(
        ((1.0, 2.0, 3.0), (-2.0, 4.0, 1.0), (0.5, -1.0, 3.0))
    )[:dimension, :dimension]

    if piecewise_constant:
        scalar_coefficients = np.full(scalar_basis.N, 5.0)
    else:
        scalar_coefficients = 5.0 + scalar_gradient @ scalar_basis.doflocs
    scalar_field = evaluate_scalar_field(
        scalar_basis.tabulated_shape,
        scalar_basis.tabulated_gradients,
        scalar_coefficients[scalar_basis.element_dofs].T,
    )

    local_dofs = np.asarray(vector_basis.element_dofs, dtype=np.int64)
    component_by_local_dof = np.empty(local_dofs.shape[0], dtype=np.int64)
    for local_dof, basis_field in enumerate(vector_basis.basis):
        basis_values = np.asarray(basis_field[0], dtype=float)
        component_by_local_dof[local_dof] = int(
            np.argmax(np.linalg.norm(basis_values, axis=(1, 2)))
        )
    component_by_global_dof = np.full(vector_basis.N, -1, dtype=np.int64)
    for element in range(local_dofs.shape[1]):
        component_by_global_dof[local_dofs[:, element]] = component_by_local_dof
    if np.any(component_by_global_dof < 0):
        raise AssertionError("vector basis contains an unclassified global DOF")
    vector_coefficients = np.empty(vector_basis.N, dtype=float)
    for dof, component in enumerate(component_by_global_dof):
        if piecewise_constant:
            vector_coefficients[dof] = 0.4 * (component + 1)
        else:
            vector_coefficients[dof] = (
                0.4
                + displacement_gradient[component]
                @ vector_basis.doflocs[:, dof]
            )
    vector_field = evaluate_vector_dof_field(
        np.stack(
            tuple(np.asarray(field[0], dtype=float) for field in vector_basis.basis)
        ),
        np.stack(
            tuple(
                np.asarray(field[0].grad, dtype=float)
                for field in vector_basis.basis
            )
        ),
        vector_coefficients[vector_basis.element_dofs],
    )

    expected_scalar_gradient = (
        np.zeros(dimension) if piecewise_constant else scalar_gradient
    )
    expected_displacement_gradient = (
        np.zeros((dimension, dimension))
        if piecewise_constant
        else displacement_gradient
    )
    coordinates = np.asarray(scalar_basis.global_coordinates, dtype=float)
    expected_scalar_values = (
        np.full(scalar_field.values.shape, 5.0)
        if piecewise_constant
        else 5.0
        + np.einsum("d,eqd->eq", scalar_gradient, coordinates)
    )
    vector_coordinates = np.asarray(vector_basis.global_coordinates, dtype=float)
    expected_vector_values = (
        np.broadcast_to(
            0.4 * np.arange(1, dimension + 1), vector_field.values.shape
        )
        if piecewise_constant
        else 0.4
        + np.einsum(
            "cd,eqd->eqc", displacement_gradient, vector_coordinates
        )
    )
    np.testing.assert_allclose(
        scalar_field.values, expected_scalar_values, atol=2.0e-11
    )
    np.testing.assert_allclose(
        scalar_field.gradients,
        np.broadcast_to(expected_scalar_gradient, scalar_field.gradients.shape),
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        vector_field.gradients,
        np.broadcast_to(
            expected_displacement_gradient, vector_field.gradients.shape
        ),
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        vector_field.values, expected_vector_values, atol=2.0e-11
    )
    np.testing.assert_allclose(
        vector_field.small_strain,
        np.broadcast_to(
            0.5
            * (expected_displacement_gradient + expected_displacement_gradient.T),
            vector_field.small_strain.shape,
        ),
        atol=2.0e-11,
    )
