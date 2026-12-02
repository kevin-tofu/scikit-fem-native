"""Validate a saved GridapTopOpt wheel level set with skfemntv.

This is a cross-code geometry/volume checkpoint, not a level-set optimizer.
It coalesces the per-cell duplicate points in Gridap's ``Omega_act`` VTU,
reconstructs the P1 level set with :class:`skfemntv.LevelSet`, and compares
the resulting cut volume fraction with the saved Gridap optimization history.
The canonicalized VTU is useful as a clean input for subsequent native solves.

Example::

    PYTHONPATH=packages/skfem-native/python python \
      packages/skfem-native/examples/verify_wheel_levelset_reference.py \
      packages/skfem-native/tutorial-output/wheel/\
Wheel_3d-optimized-levelset-vf050-gridap-org-b.vtu \
      --target-volume-fraction 0.5 \
      --history packages/skfem-native/tutorial-output/wheel/\
optimization-history-vf050-gridap-org-b.csv

The installed editable-package redirector can take precedence over
``PYTHONPATH`` in some environments. If it imports a different checkout,
run with the intended skfemntv source tree as the active project environment.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import meshio
import numpy as np
from scipy.spatial import cKDTree

import skfemntv


def _coalesce_point_field(
    values: np.ndarray,
    inverse: np.ndarray,
    point_count: int,
    *,
    name: str,
    tolerance: float,
) -> tuple[np.ndarray, float]:
    """Merge duplicated VTK point data and return its maximum spread."""
    field = np.asarray(values)
    if field.shape[0] != len(inverse):
        raise ValueError(
            f"point field {name!r} has {field.shape[0]} values; "
            f"expected {len(inverse)}"
        )
    flattened = field.reshape(len(inverse), -1)
    minimum = np.full((point_count, flattened.shape[1]), np.inf)
    maximum = np.full((point_count, flattened.shape[1]), -np.inf)
    np.minimum.at(minimum, inverse, flattened)
    np.maximum.at(maximum, inverse, flattened)
    spread = float(np.max(maximum - minimum, initial=0.0))
    if spread > tolerance:
        raise ValueError(
            f"duplicated coordinates have inconsistent {name!r}: "
            f"max spread {spread:.3e} exceeds {tolerance:.3e}"
        )
    merged = np.zeros_like(minimum, dtype=np.result_type(field.dtype, np.float64))
    np.add.at(merged, inverse, flattened)
    counts = np.bincount(inverse, minlength=point_count)
    merged /= counts[:, None]
    return merged.reshape((point_count, *field.shape[1:])), spread


def _coalesce_coordinates(
    raw_points: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Merge VTK copies of one mesh vertex despite roundoff-sized drift."""
    exact_points, raw_to_exact = np.unique(
        np.asarray(raw_points, dtype=float), axis=0, return_inverse=True
    )
    parents = np.arange(len(exact_points), dtype=np.int64)

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = int(parents[index])
        return index

    for first, second in cKDTree(exact_points).query_pairs(tolerance):
        first_root = root(first)
        second_root = root(second)
        if first_root != second_root:
            parents[second_root] = first_root

    _, exact_to_node = np.unique(
        np.fromiter((root(i) for i in range(len(parents))), dtype=np.int64),
        return_inverse=True,
    )
    point_count = int(exact_to_node.max(initial=-1)) + 1
    points = np.zeros((point_count, 3), dtype=float)
    np.add.at(points, exact_to_node, exact_points)
    counts = np.bincount(exact_to_node, minlength=point_count)
    points /= counts[:, None]
    maximum_deviation = float(
        np.max(np.linalg.norm(exact_points - points[exact_to_node], axis=1), initial=0.0)
    )
    if maximum_deviation > tolerance:
        raise ValueError(
            "coordinate coalescing formed a cluster wider than the requested "
            f"tolerance: max deviation={maximum_deviation:.3e}, "
            f"tolerance={tolerance:.3e}"
        )
    return points, exact_to_node[raw_to_exact], len(exact_points), maximum_deviation


def _last_history_volume_residual(path: Path) -> float:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream, skipinitialspace=True)
        last_row: dict[str, str] | None = None
        for row in rows:
            last_row = row
    if last_row is None or "Vol" not in last_row:
        raise ValueError(f"history has no final Vol value: {path}")
    return float(last_row["Vol"])


def verify(args: argparse.Namespace) -> tuple[Path, float, float]:
    source = meshio.read(args.input)
    if "tetra" not in source.cells_dict:
        raise ValueError("reference VTU must contain linear tetrahedra")
    if "φ" not in source.point_data:
        raise ValueError("reference VTU is missing the Gridap level-set field 'φ'")

    points, inverse, exact_point_count, coordinate_deviation = _coalesce_coordinates(
        source.points,
        args.coordinate_tolerance,
    )
    tetrahedra = np.asarray(source.cells_dict["tetra"], dtype=np.int64)
    # Keep Gridap's cell order: its SkeletonTriangulation takes the first
    # incident cell in this order as the plus trace for facet stabilization.
    # Sorting cells here would silently change the level-set update.
    cells = inverse[tetrahedra]
    canonical_cells = np.sort(cells, axis=1)
    if len(np.unique(canonical_cells, axis=0)) != len(tetrahedra):
        raise ValueError("coalescing coordinates produced duplicate tetrahedra")

    merged_fields: dict[str, np.ndarray] = {}
    spreads: dict[str, float] = {}
    # Gridap's displacement and |grad(phi)| are not single-valued at all
    # duplicated output points. Reconstruct only the continuous P1 design
    # field; do not average discontinuous physical fields across cells.
    merged_fields["φ"], spreads["φ"] = _coalesce_point_field(
        source.point_data["φ"],
        inverse,
        len(points),
        name="φ",
        tolerance=args.field_tolerance,
    )
    level_set_values = np.asarray(merged_fields["φ"]).reshape(-1)
    mesh = skfemntv.MeshTet(points.T, cells.T)
    level_set = skfemntv.LevelSet(level_set_values, tolerance=0.0)
    classification = level_set.classify(mesh)
    cut_volume = level_set.cut_quadrature(
        mesh, side="inside", intorder=args.integration_order
    ).diagnostics.total_measure

    cell_coordinates = points[cells]
    edge_1 = cell_coordinates[:, 1] - cell_coordinates[:, 0]
    edge_2 = cell_coordinates[:, 2] - cell_coordinates[:, 0]
    edge_3 = cell_coordinates[:, 3] - cell_coordinates[:, 0]
    background_volume = float(
        np.sum(np.abs(np.einsum("ij,ij->i", np.cross(edge_1, edge_2), edge_3)))
        / 6.0
    )
    if background_volume <= 0.0:
        raise ValueError("reconstructed active mesh has zero volume")
    volume_fraction = cut_volume / background_volume
    fraction_residual = volume_fraction - args.target_volume_fraction

    history_residual = None
    if args.history is not None:
        history_residual = _last_history_volume_residual(args.history)
        history_difference = abs(fraction_residual - history_residual)
        if history_difference > args.history_tolerance:
            raise AssertionError(
                "native cut-volume residual does not match Gridap history: "
                f"native={fraction_residual:.12g}, "
                f"history={history_residual:.12g}, "
                f"difference={history_difference:.3e}, "
                f"tolerance={args.history_tolerance:.3e}"
            )

    output = args.output or args.input.with_name(
        f"{args.input.stem}-skfemntv-checked.vtu"
    )
    output_cell_data = {
        "skfemntv_classification": [classification.labels.astype(np.int8)],
        "skfemntv_active": [np.isin(np.arange(mesh.nelements), classification.active).astype(np.int8)],
    }
    meshio.write(
        output,
        meshio.Mesh(
            points=points,
            cells=[("tetra", cells)],
            point_data=merged_fields,
            cell_data=output_cell_data,
        ),
        file_format="vtu",
    )

    print(f"source={args.input}")
    print(f"native_output={output}")
    print(
        f"raw_points={len(source.points)} exact_unique_points={exact_point_count} "
        f"coalesced_points={len(points)} tetrahedra={len(cells)} "
        f"coordinate_merge_max_deviation={coordinate_deviation:.3e}"
    )
    print(
        "native_levelset_cells="
        f"inside:{classification.diagnostics.inside_count},"
        f"cut:{classification.diagnostics.cut_count},"
        f"outside:{classification.diagnostics.outside_count}"
    )
    print(
        f"native_cut_volume={cut_volume:.12g} "
        f"active_mesh_volume={background_volume:.12g} "
        f"volume_fraction={volume_fraction:.12g} "
        f"target={args.target_volume_fraction:.12g} "
        f"fraction_residual={fraction_residual:.12g}"
    )
    if history_residual is not None:
        print(
            f"gridap_history_fraction_residual={history_residual:.12g} "
            f"absolute_difference={abs(fraction_residual-history_residual):.3e}"
        )
    print(
        "max_duplicate_field_spread="
        + ", ".join(f"{name}:{spread:.3e}" for name, spread in spreads.items())
    )
    print(
        "checkpoint=level-set geometry and volume only; this script does not "
        "compute shape derivatives or evolve the design"
    )
    return output, volume_fraction, fraction_residual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Gridap Omega_act_*.vtu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--target-volume-fraction", type=float, default=0.5)
    parser.add_argument("--integration-order", type=int, default=2)
    parser.add_argument("--coordinate-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--field-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--history-tolerance", type=float, default=5.0e-5)
    args = parser.parse_args()
    if not 0.0 < args.target_volume_fraction < 1.0:
        parser.error("--target-volume-fraction must be between 0 and 1")
    if args.integration_order < 1:
        parser.error("--integration-order must be positive")
    if (
        args.field_tolerance < 0.0
        or args.history_tolerance < 0.0
        or args.coordinate_tolerance <= 0.0
    ):
        parser.error("tolerances must be nonnegative")
    if not args.input.is_file():
        parser.error(f"input VTU does not exist: {args.input}")
    if args.history is not None and not args.history.is_file():
        parser.error(f"history CSV does not exist: {args.history}")
    verify(args)


if __name__ == "__main__":
    main()
