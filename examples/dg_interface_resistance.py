"""Steady layered heat conduction with a finite thermal interface resistance.

The solution is piecewise linear in the vertical coordinate and is compared
with the exact 1D resistance-network solution. DG unknowns are coupled with
SIPG on bulk faces and a conductance penalty on the material interface.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

import skfemntv
from skfemntv.helpers import avg, dot, grad, jump, normal_grad


@dataclass(frozen=True)
class HeatResistanceResult:
    resolution: int
    dofs: int
    l2_temperature_error: float
    relative_l2_temperature_error: float
    exact_flux: float
    recovered_flux_lower: float
    recovered_flux_upper: float
    interface_temperature_lower: float
    interface_temperature_upper: float
    exact_temperature_jump: float
    recovered_temperature_jump: float
    interface_jump_error: float


@dataclass(frozen=True)
class HeatResistanceFields:
    points: np.ndarray
    triangles: np.ndarray
    cell_temperature: np.ndarray
    interface_y: float


def exact_temperature(
    y: np.ndarray,
    *,
    interface_y: float,
    k_lower: float,
    k_upper: float,
    resistance: float,
    bottom_temperature: float,
    top_temperature: float,
) -> np.ndarray:
    lower_thickness = interface_y
    upper_thickness = 1.0 - interface_y
    total_resistance = (
        lower_thickness / k_lower
        + resistance
        + upper_thickness / k_upper
    )
    flux = (bottom_temperature - top_temperature) / total_resistance
    lower_interface_temperature = (
        bottom_temperature - flux * lower_thickness / k_lower
    )
    upper_interface_temperature = (
        lower_interface_temperature - flux * resistance
    )
    values = np.empty_like(np.asarray(y, dtype=np.float64))
    lower = y <= interface_y
    values[lower] = (
        bottom_temperature - flux * y[lower] / k_lower
    )
    values[~lower] = (
        upper_interface_temperature
        - flux * (y[~lower] - interface_y) / k_upper
    )
    return values


def solve_heat_resistance(
    resolution: int,
) -> tuple[HeatResistanceResult, HeatResistanceFields]:
    if resolution < 4 or resolution % 2:
        raise ValueError("resolution must be an even integer >= 4")

    interface_y = 0.5
    k_lower, k_upper = 2.0, 5.0
    resistance = 0.15
    bottom_temperature, top_temperature = 1.0, 0.0
    axis = np.linspace(0.0, 1.0, resolution + 1)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    element = skfemntv.ElementVector(
        skfemntv.ElementDG(skfemntv.ElementTriP1()), dim=1
    )
    basis = skfemntv.Basis(mesh, element, intorder=4)

    volume_coordinates = basis.global_coordinates
    conductivity = np.where(
        volume_coordinates[:, :, 1] < interface_y, k_lower, k_upper
    )

    @skfemntv.BilinearForm
    def volume_diffusion(u, v, w):
        return w.conductivity * dot(grad(u), grad(v))

    matrix = skfemntv.asm(
        volume_diffusion, basis, conductivity=conductivity
    )

    interior_facets = mesh.interior_facets()
    facet_centers = mesh.p[:, mesh.facets[:, interior_facets]].mean(axis=1)
    interface_facets = interior_facets[
        np.isclose(facet_centers[1], interface_y, atol=1.0e-12)
    ]
    bulk_facets = np.setdiff1d(interior_facets, interface_facets)
    if not len(interface_facets):
        raise RuntimeError("the material interface has no mesh facets")

    bulk_bases = [
        skfemntv.InteriorFacetBasis(
            mesh,
            element,
            facets=bulk_facets,
            side=side,
            intorder=4,
        )
        for side in (0, 1)
    ]
    facet_y = bulk_bases[0].global_coordinates[:, :, 1]
    facet_conductivity = np.where(
        facet_y < interface_y, k_lower, k_upper
    )
    cell_size = 1.0 / resolution
    penalty = 24.0 * facet_conductivity / cell_size

    @skfemntv.BilinearForm
    def bulk_sipg(u, v, w):
        jump_u, jump_v = jump(w, u, v)
        return (
            w.penalty * dot(jump_u, jump_v)
            - w.conductivity
            * dot(avg(normal_grad(w, u)), jump_v)
            - w.conductivity
            * dot(jump_u, avg(normal_grad(w, v)))
        )

    matrix += skfemntv.asm(
        bulk_sipg,
        bulk_bases,
        bulk_bases,
        conductivity=facet_conductivity,
        penalty=penalty,
    )

    interface_bases = [
        skfemntv.InteriorFacetBasis(
            mesh,
            element,
            facets=interface_facets,
            side=side,
            intorder=4,
        )
        for side in (0, 1)
    ]
    conductance = np.full_like(
        interface_bases[0].global_coordinates[:, :, 1], 1.0 / resistance
    )

    @skfemntv.BilinearForm
    def finite_resistance(u, v, w):
        jump_u, jump_v = jump(w, u, v)
        return w.conductance * dot(jump_u, jump_v)

    matrix += skfemntv.asm(
        finite_resistance,
        interface_bases,
        interface_bases,
        conductance=conductance,
    )

    # Strongly prescribe temperature only on the bottom and top.  The sides
    # are insulated and the resistance interface remains a natural coupling.
    boundary_facets = mesh.boundary_facets()
    boundary_y = mesh.p[1, mesh.facets[:, boundary_facets]].mean(axis=0)
    bottom_facets = boundary_facets[np.isclose(boundary_y, 0.0)]
    top_facets = boundary_facets[np.isclose(boundary_y, 1.0)]
    fixed_dofs: list[int] = []
    fixed_values: list[float] = []
    for facets, prescribed in (
        (bottom_facets, bottom_temperature),
        (top_facets, top_temperature),
    ):
        for facet in facets:
            cell = int(mesh.f2t[0, facet])
            for node in mesh.facets[:, facet]:
                local = int(np.flatnonzero(mesh.t[:, cell] == node)[0])
                fixed_dofs.append(int(basis.element_dofs[local, cell]))
                fixed_values.append(prescribed)
    fixed = np.asarray(fixed_dofs, dtype=np.int64)
    prescribed = np.asarray(fixed_values, dtype=np.float64)
    fixed, first = np.unique(fixed, return_index=True)
    prescribed = prescribed[first]
    free = np.setdiff1d(np.arange(basis.N), fixed)
    solution = np.zeros(basis.N, dtype=np.float64)
    solution[fixed] = prescribed
    rhs = np.zeros(basis.N, dtype=np.float64)
    rhs[free] -= matrix[free][:, fixed] @ solution[fixed]
    solution[free] = spsolve(csr_matrix(matrix[free][:, free]), rhs[free])

    exact_at_points = exact_temperature(
        volume_coordinates[:, :, 1],
        interface_y=interface_y,
        k_lower=k_lower,
        k_upper=k_upper,
        resistance=resistance,
        bottom_temperature=bottom_temperature,
        top_temperature=top_temperature,
    )
    numerical = basis.interpolate(solution).value
    error_squared = float(np.sum(basis.dx * (numerical - exact_at_points) ** 2))
    exact_squared = float(np.sum(basis.dx * exact_at_points**2))

    flux_exact = (bottom_temperature - top_temperature) / (
        interface_y / k_lower
        + resistance
        + (1.0 - interface_y) / k_upper
    )
    side_zero = np.asarray(interface_bases[0].interpolate(solution).value).reshape(-1)
    side_one = np.asarray(interface_bases[1].interpolate(solution).value).reshape(-1)
    # Determine which trace belongs to the lower material from adjacent cells.
    side_zero_cells = mesh.f2t[0, interface_facets]
    side_zero_is_lower = (
        mesh.p[1, mesh.t[:, side_zero_cells]].mean(axis=0) < interface_y
    )
    trace_lower = np.repeat(
        side_zero_is_lower, interface_bases[0].dx.shape[1]
    )
    lower_values = np.where(trace_lower, side_zero, side_one)
    upper_values = np.where(trace_lower, side_one, side_zero)
    interface_weights = interface_bases[0].dx.reshape(-1)
    interface_jump = lower_values - upper_values
    recovered_jump = float(
        interface_weights @ interface_jump / np.sum(interface_weights)
    )
    expected_jump = resistance * flux_exact

    cell_centers_y = mesh.p[1, mesh.t].mean(axis=0)
    lower_cells = np.flatnonzero(cell_centers_y < interface_y)
    upper_cells = np.flatnonzero(cell_centers_y > interface_y)
    gradient = np.asarray(basis.interpolate(solution).grad)
    if gradient.shape[0] == 1:
        gradient = gradient[0]
    gradient_y = gradient[1]
    lower_flux = -k_lower * float(np.mean(gradient_y[lower_cells, :]))
    upper_flux = -k_upper * float(np.mean(gradient_y[upper_cells, :]))

    fields = HeatResistanceFields(
        points=mesh.p.T,
        triangles=mesh.t.T,
        cell_temperature=np.mean(solution[basis.element_dofs], axis=0),
        interface_y=interface_y,
    )
    result = HeatResistanceResult(
        resolution=resolution,
        dofs=int(basis.N),
        l2_temperature_error=float(np.sqrt(error_squared)),
        relative_l2_temperature_error=float(
            np.sqrt(error_squared / exact_squared)
        ),
        exact_flux=float(flux_exact),
        recovered_flux_lower=lower_flux,
        recovered_flux_upper=upper_flux,
        interface_temperature_lower=float(
            interface_weights @ lower_values / np.sum(interface_weights)
        ),
        interface_temperature_upper=float(
            interface_weights @ upper_values / np.sum(interface_weights)
        ),
        exact_temperature_jump=float(expected_jump),
        recovered_temperature_jump=recovered_jump,
        interface_jump_error=abs(recovered_jump - expected_jump),
    )
    return result, fields


def write_results(
    output_dir: Path,
    results: list[HeatResistanceResult],
    fields: HeatResistanceFields,
) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    import meshio

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "dg-interface-resistance.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=tuple(HeatResistanceResult.__dataclass_fields__)
        )
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)

    triangulation = mtri.Triangulation(
        fields.points[:, 0], fields.points[:, 1], fields.triangles
    )
    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    image = axis.tripcolor(
        triangulation,
        facecolors=fields.cell_temperature,
        shading="flat",
        cmap="inferno",
    )
    axis.axhline(fields.interface_y, color="cyan", linewidth=1.5)
    axis.set_aspect("equal")
    axis.set(xlabel="$x$", ylabel="$y$", title="DG temperature with finite interface resistance")
    figure.colorbar(image, ax=axis, label="$T$")
    figure.savefig(output_dir / "dg-interface-resistance.png", dpi=180)
    plt.close(figure)

    duplicated_points = fields.points[fields.triangles].reshape(-1, 2)
    duplicated_cells = np.arange(len(duplicated_points)).reshape(-1, 3)
    mesh = meshio.Mesh(
        points=np.column_stack((duplicated_points, np.zeros(len(duplicated_points)))),
        cells=[("triangle", duplicated_cells)],
        point_data={
            "cell_average_temperature": np.repeat(
                fields.cell_temperature, 3
            )
        },
    )
    meshio.write(output_dir / "dg-interface-resistance.vtu", mesh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", type=int, nargs="+", default=(8, 16, 32))
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args()
    results: list[HeatResistanceResult] = []
    final_fields: HeatResistanceFields | None = None
    print("DG P1 heat conduction with finite interface resistance")
    print("resolution  dofs  relative_L2_error  flux_FE(lower/upper)  interface_T(lower/upper)  jump_FE/exact")
    for resolution in arguments.resolutions:
        result, fields = solve_heat_resistance(resolution)
        results.append(result)
        final_fields = fields
        print(
            f"{result.resolution:10d}  {result.dofs:5d}  "
            f"{result.relative_l2_temperature_error:16.6e}  "
            f"{result.recovered_flux_lower:8.4f}/{result.recovered_flux_upper:8.4f}  "
            f"{result.interface_temperature_lower:8.4f}/{result.interface_temperature_upper:8.4f}  "
            f"{result.recovered_temperature_jump:8.4f}/{result.exact_temperature_jump:8.4f}"
        )
    if arguments.output_dir is not None and final_fields is not None:
        write_results(arguments.output_dir, results, final_fields)


if __name__ == "__main__":
    main()
