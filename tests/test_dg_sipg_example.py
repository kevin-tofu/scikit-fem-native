from pathlib import Path
import runpy

import numpy as np
import skfem

import skfemntv
from skfem.helpers import dot as reference_dot
from skfem.helpers import jump as reference_jump
from skfemntv.helpers import avg,dot,jump,normal_grad

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples" / "dg_sipg_poisson.py"
)


def test_sipg_poisson_example_converges_under_mesh_refinement():
    solve = runpy.run_path(str(EXAMPLE))["solve"]
    coarse_error, coarse_dofs = solve(8)
    fine_error, fine_dofs = solve(16)

    assert fine_dofs == 4 * coarse_dofs
    assert fine_error < coarse_error / 3.5


def test_sipg_interior_form_matches_scikit_fem_blocks():
    axis = np.linspace(0.0, 1.0, 4)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    reference_mesh = skfem.MeshTri(mesh.p, mesh.t)
    element = skfemntv.ElementVector(
        skfemntv.ElementDG(skfemntv.ElementTriP1()), dim=1
    )
    reference_element = skfem.ElementDG(skfem.ElementTriP1())
    bases = [
        skfemntv.InteriorFacetBasis(mesh, element, side=side, intorder=2)
        for side in (0, 1)
    ]
    reference_bases = [
        skfem.InteriorFacetBasis(
            reference_mesh, reference_element, side=side, intorder=2
        )
        for side in (0, 1)
    ]
    penalty = 40.0

    @skfemntv.BilinearForm
    def native_sipg(u, v, w):
        jump_u, jump_v = jump(w, u, v)
        return (
            penalty * dot(jump_u, jump_v)
            - dot(avg(normal_grad(w, u)), jump_v)
            - dot(jump_u, avg(normal_grad(w, v)))
        )

    @skfem.BilinearForm
    def reference_sipg(u, v, w):
        jump_u, jump_v = reference_jump(w, u, v)
        return (
            penalty * jump_u * jump_v
            - 0.5 * reference_dot(w.n, u.grad) * jump_v
            - 0.5 * jump_u * reference_dot(w.n, v.grad)
        )

    actual = skfemntv.asm(native_sipg, bases, bases)
    expected = skfem.asm(reference_sipg, reference_bases, reference_bases)
    np.testing.assert_allclose(
        actual.toarray(), expected.toarray(), rtol=6e-12, atol=6e-12
    )
