"""Solve a two-material diffusion problem across an implicit interface.

Run from the repository root with::

    PYTHONPATH=packages/skfem-native/python python \
        packages/skfem-native/examples/levelset_nitsche_transmission.py

The circular interface is coupled by symmetric Nitsche terms.  This uses two
independent subdomain fields and implicit-interface quadrature; it is a CutFEM
transmission example, not the shifted-Heaviside XFEM approximation.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import spsolve

import skfemntv
from skfemntv.cut_basis import CutCellBasis, ImplicitFacetBasis
from skfemntv.helpers import dot, grad
from skfemntv.implicit_interface import ImplicitInterfacePair
from skfemntv.linear_form import NativeLinearForm


def solve(resolution: int) -> tuple[float, float, float]:
    """Return L2 error, maximum interface jump, and matrix asymmetry."""
    axis = np.linspace(0.0, 1.0, resolution + 1)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    basis = skfemntv.Basis(
        mesh,
        skfemntv.ElementVector(skfemntv.ElementTriP1(), dim=1),
        intorder=2,
    )
    radius = 0.31
    level_set = skfemntv.LevelSet(
        lambda x: (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 - radius**2
    )
    classification = level_set.classify(mesh)
    inside = CutCellBasis(
        basis,
        level_set.cut_quadrature(
            mesh, side="inside", classification=classification, intorder=4
        ),
    )
    outside = CutCellBasis(
        basis,
        level_set.cut_quadrature(
            mesh, side="outside", classification=classification, intorder=4
        ),
    )

    conductivity_inside = 1.0
    conductivity_outside = 4.0
    radial_coefficient_inside = 1.0
    radial_coefficient_outside = (
        conductivity_inside
        * radial_coefficient_inside
        / conductivity_outside
    )
    offset_inside = (
        radial_coefficient_outside - radial_coefficient_inside
    ) * radius**2
    source = -4.0 * conductivity_inside * radial_coefficient_inside

    @skfemntv.BilinearForm
    def diffusion(u, v, w):
        return w.conductivity * dot(grad(u), grad(v))

    inside_matrix = skfemntv.asm(
        diffusion, inside, conductivity=conductivity_inside
    )
    outside_matrix = skfemntv.asm(
        diffusion, outside, conductivity=conductivity_outside
    )
    inside_load, _ = NativeLinearForm(inside).assemble(
        value=np.array([source], dtype=np.float64)
    )
    outside_load, _ = NativeLinearForm(outside).assemble(
        value=np.array([source], dtype=np.float64)
    )
    inside_load = np.pad(inside_load, (0, basis.N - len(inside_load)))
    outside_load = np.pad(outside_load, (0, basis.N - len(outside_load)))

    interface_rule = level_set.interface_quadrature(mesh, intorder=4)
    negative_trace = ImplicitFacetBasis(
        basis, interface_rule, side="negative"
    )
    positive_trace = ImplicitFacetBasis(
        basis, interface_rule, side="positive"
    )
    interface = ImplicitInterfacePair(negative_trace, positive_trace)
    penalty = 30.0 * conductivity_outside * resolution

    flux_weights = (
        0.5 * conductivity_inside,
        -0.5 * conductivity_outside,
    )
    weighted_consistency = (
        interface.assemble_traces(
            (1.0, -1.0),
            flux_weights,
            row_kind="value",
            column_kind="normal_gradient",
            coefficient=-1.0,
        )
        + interface.assemble_traces(
            flux_weights,
            (1.0, -1.0),
            row_kind="normal_gradient",
            column_kind="value",
            coefficient=-1.0,
        )
    )
    penalty_matrix = interface.assemble_traces(
        (1.0, -1.0),
        (1.0, -1.0),
        coefficient=penalty,
    )

    system = bmat(
        [
            [inside_matrix, None],
            [None, outside_matrix],
        ],
        format="csr",
    ) + weighted_consistency + penalty_matrix
    asymmetry = float(np.max(np.abs((system - system.T).data), initial=0.0))
    rhs = np.concatenate((inside_load, outside_load))

    inside_active = np.flatnonzero(inside_matrix.diagonal() > 0.0)
    outside_active = np.flatnonzero(outside_matrix.diagonal() > 0.0)
    boundary_nodes = mesh.boundary_nodes()
    boundary_dofs = np.intersect1d(
        basis.get_dofs(nodes=boundary_nodes).all(), outside_active
    )
    coordinates = mesh.p[:, boundary_nodes]
    boundary_values = radial_coefficient_outside * np.sum(
        (coordinates - 0.5) ** 2, axis=0
    )
    boundary_values_by_dof = np.zeros(basis.N)
    boundary_values_by_dof[basis.get_dofs(nodes=boundary_nodes).all()] = (
        boundary_values
    )
    fixed = basis.N + boundary_dofs
    active = np.concatenate((inside_active, basis.N + outside_active))
    free = np.setdiff1d(active, fixed, assume_unique=False)
    solution = np.zeros(2 * basis.N)
    solution[fixed] = boundary_values_by_dof[boundary_dofs]
    reduced_rhs = rhs[free] - system[free][:, fixed] @ solution[fixed]
    solution[free] = spsolve(system[free][:, free], reduced_rhs)

    inside_exact = radial_coefficient_inside * np.sum(
        (inside.points - 0.5) ** 2, axis=1
    ) + offset_inside
    outside_exact = radial_coefficient_outside * np.sum(
        (outside.points - 0.5) ** 2, axis=1
    )
    inside_error = inside.interpolate(solution[: basis.N]).value - inside_exact
    outside_error = (
        outside.interpolate(solution[basis.N :]).value - outside_exact
    )
    error = np.sqrt(
        inside.integrate(inside_error**2)
        + outside.integrate(outside_error**2)
    )
    negative_value = negative_trace.interpolate(solution[: basis.N]).value
    positive_value = positive_trace.interpolate(solution[basis.N :]).value
    interface_jump = float(np.max(np.abs(negative_value - positive_value)))
    return float(error), interface_jump, asymmetry


def main() -> None:
    print("Two-material diffusion / symmetric Nitsche interface coupling")
    print("resolution  piecewise_L2_error  max_interface_jump  matrix_asymmetry")
    for resolution in (8, 16, 32):
        error, interface_jump, asymmetry = solve(resolution)
        print(
            f"{resolution:10d}  {error:18.6e}  {interface_jump:18.6e}"
            f"  {asymmetry:16.6e}"
        )


if __name__ == "__main__":
    main()
