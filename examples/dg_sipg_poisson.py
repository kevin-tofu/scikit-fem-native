"""Solve a Poisson problem with the scalar P1 symmetric interior penalty method.

Run from the repository root with::

    PYTHONPATH=packages/skfem-native/python python \
        packages/skfem-native/examples/dg_sipg_poisson.py

This example uses native volume and interior-facet form assembly. Homogeneous
Dirichlet data are imposed strongly at boundary trace nodes.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

import skfemntv
from skfemntv.helpers import avg, dot, grad, jump, normal_grad


def solve(resolution: int) -> tuple[float, int]:
    """Return the L2 error and number of scalar DG unknowns."""
    axis = np.linspace(0.0, 1.0, resolution + 1)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    basis = skfemntv.Basis(
        mesh,
        skfemntv.ElementVector(
            skfemntv.ElementDG(skfemntv.ElementTriP1()), dim=1
        ),
        intorder=4,
    )

    @skfemntv.BilinearForm
    def volume_laplace(u, v, w):
        return dot(grad(u), grad(v))

    volume_matrix = skfemntv.asm(volume_laplace, basis)

    interior = [
        skfemntv.InteriorFacetBasis(
            mesh,
            skfemntv.ElementVector(
                skfemntv.ElementDG(skfemntv.ElementTriP1()), dim=1
            ),
            side=side,
            intorder=4,
        )
        for side in (0, 1)
    ]
    penalty = 24.0 / (1.0 / resolution)

    @skfemntv.BilinearForm
    def sipg_interior(u, v, w):
        jump_u, jump_v = jump(w, u, v)
        return (
            penalty * dot(jump_u, jump_v)
            - dot(avg(normal_grad(w, u)), jump_v)
            - dot(jump_u, avg(normal_grad(w, v)))
        )

    matrix = volume_matrix + skfemntv.asm(
        sipg_interior, interior, interior
    )

    @skfemntv.LinearForm
    def load(v, w):
        return v * w.force

    x = basis.global_coordinates[:, :, 0]
    y = basis.global_coordinates[:, :, 1]
    force = 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    right_hand_side = skfemntv.asm(load, basis, force=force)

    # Each DG cell owns its vertex DOFs.  Constrain only the local trace DOFs
    # whose vertices lie on the exterior boundary; this imposes u=0 there.
    boundary_dofs: set[int] = set()
    for facet in mesh.boundary_facets():
        cell = int(mesh.f2t[0, facet])
        facet_nodes = mesh.facets[:, facet]
        cell_nodes = mesh.t[:, cell]
        for node in facet_nodes:
            local = int(np.flatnonzero(cell_nodes == node)[0])
            boundary_dofs.add(int(basis.element_dofs[local, cell]))

    constrained = np.fromiter(sorted(boundary_dofs), dtype=np.int64)
    free_mask = np.ones(basis.N, dtype=bool)
    free_mask[constrained] = False
    free = np.flatnonzero(free_mask)
    reduced_matrix = csr_matrix(matrix[free][:, free])
    coefficients = np.zeros(basis.N)
    coefficients[free] = spsolve(reduced_matrix, right_hand_side[free])

    field = basis.interpolate(coefficients).value
    exact = np.sin(np.pi * x) * np.sin(np.pi * y)
    error = float(np.sqrt(np.sum(basis.dx * (field - exact) ** 2)))
    return error, basis.N


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[8, 16, 32])
    args = parser.parse_args()
    print("DG P1 SIPG Poisson: u=sin(pi x) sin(pi y), homogeneous boundary")
    print("resolution  scalar_dofs  L2_error")
    for resolution in args.resolutions:
        error, dofs = solve(resolution)
        print(f"{resolution:10d}  {dofs:11d}  {error:.6e}")


if __name__ == "__main__":
    main()
