import numpy as np
import pytest
import skfem

import skfemntv


def test_lossless_harmonic_maxwell_form_matches_native_hcurl_assembly():
    axis = np.linspace(0.0, 1.0, 3)
    mesh = skfemntv.MeshTet.init_tensor(axis, axis, axis)
    native_basis = skfemntv.AffineTetN1Basis(mesh, intorder=3)
    reference_mesh = skfem.MeshTet(mesh.p, mesh.t[:4])
    reference_basis = skfem.Basis(reference_mesh, skfem.ElementTetN1(), intorder=3)
    edge_lookup = {tuple(edge): index for index, edge in enumerate(reference_mesh.edges.T)}
    permutation = np.asarray(
        [edge_lookup[tuple(edge)] for edge in native_basis.dof_map.topology.edges.T]
    )
    material = skfemntv.MaxwellMaterial(permeability=2.0, permittivity=0.5)
    coefficients = material.harmonic_coefficients(angular_frequency=3.0)
    weak_form = skfemntv.time_harmonic_maxwell_weak_form(material, 3.0)
    reference = skfem.asm(skfem.BilinearForm(weak_form), reference_basis).toarray()
    reference = reference[permutation][:, permutation]
    assembled = skfemntv.TetN1Assembler(native_basis).assemble_maxwell(
        mass_coefficient=coefficients.mass,
        curl_coefficient=coefficients.curl,
    ).toarray()
    np.testing.assert_allclose(assembled, reference, rtol=2.0e-13, atol=2.0e-13)


def test_maxwell_material_validates_physical_parameters():
    with pytest.raises(ValueError, match="permeability"):
        skfemntv.MaxwellMaterial(permeability=0.0, permittivity=1.0)
    with pytest.raises(ValueError, match="permittivity"):
        skfemntv.MaxwellMaterial(permeability=1.0, permittivity=-1.0)
    material = skfemntv.MaxwellMaterial(permeability=2.0, permittivity=0.5)
    with pytest.raises(ValueError, match="angular_frequency"):
        material.harmonic_coefficients(-1.0)


def test_conductive_lorentz_material_returns_real_doubled_operator_coefficients():
    pole = skfemntv.LorentzPole(
        delta_permittivity=0.3,
        resonance_frequency=3.0,
        damping=0.2,
    )
    material = skfemntv.MaxwellMaterial(
        permeability=2.0,
        permittivity=0.5,
        conductivity=0.4,
        dispersion=(pole,),
    )
    omega = 1.2
    epsilon = 0.5 + 0.3 * 3.0**2 / (3.0**2 - omega**2 - 1j * 0.2 * omega)
    coefficients = material.doubled_block_coefficients(omega)
    assert coefficients.real.curl == pytest.approx(0.5)
    assert coefficients.real.mass == pytest.approx(-omega**2 * epsilon.real)
    assert coefficients.imaginary.mass == pytest.approx(
        -omega**2 * epsilon.imag - omega * 0.4
    )
    assert coefficients.imaginary.curl == 0.0
    assert coefficients.imaginary.mass < 0.0
    with pytest.raises(ValueError, match="doubled_block_coefficients"):
        material.harmonic_coefficients(omega)


def test_conductive_doubled_weak_forms_assemble_real_hcurl_matrices():
    axis = np.linspace(0.0, 1.0, 3)
    mesh = skfemntv.MeshTet.init_tensor(axis, axis, axis)
    basis = skfemntv.AffineTetN1Basis(mesh, intorder=3)
    reference_mesh = skfem.MeshTet(mesh.p, mesh.t[:4])
    reference_basis = skfem.Basis(reference_mesh, skfem.ElementTetN1(), intorder=3)
    edge_lookup = {tuple(edge): index for index, edge in enumerate(reference_mesh.edges.T)}
    permutation = np.asarray(
        [edge_lookup[tuple(edge)] for edge in basis.dof_map.topology.edges.T]
    )
    material = skfemntv.MaxwellMaterial(
        permeability=2.0,
        permittivity=0.5,
        conductivity=0.4,
        dispersion=(skfemntv.LorentzPole(0.3, 3.0, 0.2),),
    )
    real_form, imaginary_form = skfemntv.time_harmonic_maxwell_doubled_weak_forms(
        material, 1.2
    )
    coefficients = material.doubled_block_coefficients(1.2)
    assembled_real = skfemntv.asm(skfemntv.BilinearForm(real_form), basis)
    assembled_imaginary = skfemntv.asm(skfemntv.BilinearForm(imaginary_form), basis)
    expected_real = skfemntv.TetN1Assembler(basis).assemble_maxwell(
        mass_coefficient=coefficients.real.mass,
        curl_coefficient=coefficients.real.curl,
    )
    expected_imaginary = skfemntv.TetN1Assembler(basis).assemble_maxwell(
        mass_coefficient=coefficients.imaginary.mass,
        curl_coefficient=coefficients.imaginary.curl,
    )
    reference_real = skfem.asm(skfem.BilinearForm(real_form), reference_basis)
    reference_imaginary = skfem.asm(
        skfem.BilinearForm(imaginary_form), reference_basis
    )
    reference_real = reference_real.toarray()[permutation][:, permutation]
    reference_imaginary = reference_imaginary.toarray()[permutation][:, permutation]
    np.testing.assert_allclose(assembled_real.toarray(), expected_real.toarray())
    np.testing.assert_allclose(assembled_imaginary.toarray(), expected_imaginary.toarray())
    np.testing.assert_allclose(assembled_real.toarray(), reference_real, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(
        assembled_imaginary.toarray(), reference_imaginary, rtol=2e-13, atol=2e-13
    )


def test_elementwise_material_field_assembles_layered_hcurl_operators():
    axis = np.linspace(0.0, 1.0, 3)
    mesh = skfemntv.MeshTet.init_tensor(axis, axis, axis)
    basis = skfemntv.AffineTetN1Basis(mesh, intorder=3)
    reference_mesh = skfem.MeshTet(mesh.p, mesh.t[:4])
    reference_basis = skfem.Basis(reference_mesh, skfem.ElementTetN1(), intorder=3)
    edge_lookup = {tuple(edge): index for index, edge in enumerate(reference_mesh.edges.T)}
    permutation = np.asarray(
        [edge_lookup[tuple(edge)] for edge in basis.dof_map.topology.edges.T]
    )
    centers_x = mesh.p[0, mesh.t[:4]].mean(axis=0)
    element_material_ids = (centers_x >= 0.5).astype(np.int64)
    material_field = skfemntv.MaxwellMaterialField(
        materials=(
            skfemntv.MaxwellMaterial(2.0, 0.5, conductivity=0.1),
            skfemntv.MaxwellMaterial(
                1.0,
                0.8,
                conductivity=0.4,
                dispersion=(skfemntv.LorentzPole(0.3, 3.0, 0.2),),
            ),
        ),
        element_material_ids=element_material_ids,
    )
    assert material_field.element_count == mesh.nelements
    coefficients = material_field.doubled_block_coefficients(1.2)
    assert coefficients.real.mass.shape == (mesh.nelements, 1)
    assert coefficients.imaginary.mass.shape == (mesh.nelements, 1)

    real_form, imaginary_form = skfemntv.time_harmonic_maxwell_doubled_weak_forms(
        material_field, 1.2
    )
    assembled_real = skfemntv.asm(skfemntv.BilinearForm(real_form), basis)
    assembled_imaginary = skfemntv.asm(skfemntv.BilinearForm(imaginary_form), basis)
    assembler = skfemntv.TetN1Assembler(basis)
    expected_real = assembler.assemble_maxwell(
        mass_coefficient=coefficients.real.mass,
        curl_coefficient=coefficients.real.curl,
    ).copy()
    expected_imaginary = assembler.assemble_maxwell(
        mass_coefficient=coefficients.imaginary.mass,
        curl_coefficient=coefficients.imaginary.curl,
    ).copy()
    reference_real = skfem.asm(skfem.BilinearForm(real_form), reference_basis)
    reference_imaginary = skfem.asm(
        skfem.BilinearForm(imaginary_form), reference_basis
    )
    np.testing.assert_allclose(assembled_real.toarray(), expected_real.toarray())
    np.testing.assert_allclose(
        assembled_imaginary.toarray(), expected_imaginary.toarray()
    )
    np.testing.assert_allclose(
        assembled_real.toarray(),
        reference_real.toarray()[permutation][:, permutation],
        rtol=2e-13,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        assembled_imaginary.toarray(),
        reference_imaginary.toarray()[permutation][:, permutation],
        rtol=2e-13,
        atol=2e-13,
    )


def test_elementwise_material_field_rejects_invalid_material_indices():
    material = skfemntv.MaxwellMaterial(1.0, 1.0)
    with pytest.raises(ValueError, match="invalid material index"):
        skfemntv.MaxwellMaterialField((material,), np.asarray([0, 1]))
    with pytest.raises(ValueError, match="integer array"):
        skfemntv.MaxwellMaterialField((material,), np.asarray([0.0, 0.0]))
