import numpy as np
import pytest
import skfem
from skfem.helpers import dot

import skfemntv


def _bases():
    axis = np.linspace(0.0, 1.0, 3)
    mesh = skfemntv.MeshTet.init_tensor(axis, axis, axis)
    native = skfemntv.AffineTetN1Basis(mesh, intorder=5)
    reference_mesh = skfem.MeshTet(mesh.p, mesh.t[:4])
    reference = skfem.Basis(
        reference_mesh, skfem.ElementTetN1(), intorder=5
    )
    native_to_reference = {
        tuple(edge): index for index, edge in enumerate(reference_mesh.edges.T)
    }
    permutation = np.asarray([
        native_to_reference[tuple(edge)]
        for edge in native.dof_map.topology.edges.T
    ])
    facets = mesh.facets_satisfying(
        lambda x: np.isclose(x[0], 0.0), boundaries_only=True
    )
    reference_facets = reference_mesh.facets_satisfying(
        lambda x: np.isclose(x[0], 0.0), boundaries_only=True
    )
    return native, reference_mesh, reference, permutation, facets, reference_facets


def test_tet_n1_tangential_facet_mass_matches_scikit_fem():
    native, _, reference, permutation, facets, reference_facets = _bases()
    actual = skfemntv.TetN1FacetAssembler(native, intorder=5)
    actual_matrix = actual.assemble_tangential_mass(facets, coefficient=2.3)

    @skfem.BilinearForm
    def tangential_mass(u, v, w):
        return 2.3 * (dot(u, v) - dot(u, w.n) * dot(v, w.n))

    reference_facet_basis = skfem.FacetBasis(
        reference.mesh, reference.elem, facets=reference_facets, intorder=5
    )
    expected = skfem.asm(tangential_mass, reference_facet_basis).toarray()
    expected = expected[permutation][:, permutation]
    np.testing.assert_allclose(actual_matrix.toarray(), expected, atol=2e-13)


def test_tet_n1_tangential_facet_load_matches_scikit_fem():
    native, _, reference, permutation, facets, reference_facets = _bases()
    field = lambda x: np.asarray((
        np.zeros(x.shape[1]),
        x[2],
        np.zeros(x.shape[1]),
    ))
    actual = skfemntv.TetN1FacetAssembler(native, intorder=5)
    actual_load = actual.assemble_tangential_load(facets, field)

    @skfem.LinearForm
    def incident_load(v, w):
        value = np.asarray((
            np.zeros_like(w.x[0]),
            w.x[2],
            np.zeros_like(w.x[0]),
        ))
        tangential_value = value - dot(value, w.n)[None, :] * w.n
        return dot(tangential_value, v)

    reference_facet_basis = skfem.FacetBasis(
        reference.mesh, reference.elem, facets=reference_facets, intorder=5
    )
    expected = skfem.asm(incident_load, reference_facet_basis)[permutation]
    np.testing.assert_allclose(actual_load, expected, atol=2e-13)


def test_tet_n1_facet_assembler_rejects_interior_facets():
    axis = np.linspace(0.0, 1.0, 3)
    mesh = skfemntv.MeshTet.init_tensor(axis, axis, axis)
    basis = skfemntv.AffineTetN1Basis(mesh)
    assembler = skfemntv.TetN1FacetAssembler(basis)
    with pytest.raises(ValueError, match="boundary facets only"):
        assembler.assemble_tangential_mass(mesh.interior_facets()[:1])
