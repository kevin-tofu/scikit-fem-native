"""Check cut-volume and interface-length convergence for a curved level set.

Run from the repository root with::

    PYTHONPATH=packages/skfem-native/python python \
        packages/skfem-native/examples/levelset_geometry_convergence.py

The level set is the sinusoidal geometry used in the shape-derivative paper.
Its negative region is ``0 <= x < 0.1 sin(pi y / 3)`` on the unit square, so
the volume has a closed-form value and the curved interface length has an
independent one-dimensional high-accuracy quadrature reference.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import quad

import skfemntv


@dataclass(frozen=True)
class GeometryConvergenceSample:
    resolution: int
    triangle_count: int
    volume: float
    volume_absolute_error: float
    interface_length: float
    interface_length_absolute_error: float


def reference_geometry() -> tuple[float, float]:
    """Return exact area and high-accuracy arc length for the reference curve."""
    exact_volume = 0.15 / np.pi
    slope_scale = 0.1 * np.pi / 3.0
    exact_length, _ = quad(
        lambda y: np.sqrt(
            1.0 + (slope_scale * np.cos(np.pi * y / 3.0)) ** 2
        ),
        0.0,
        1.0,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    return float(exact_volume), float(exact_length)


def geometry_sample(resolution: int) -> GeometryConvergenceSample:
    """Integrate the subdomain area and zero-interface length on a Tri mesh."""
    axis = np.linspace(0.0, 1.0, resolution + 1)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    level_set = skfemntv.LevelSet(
        lambda x: x[0] - 0.1 * np.sin(np.pi * x[1] / 3.0),
        tolerance=0.0,
    )
    exact_volume, exact_length = reference_geometry()
    volume = level_set.cut_quadrature(
        mesh, side="inside", intorder=3
    ).weights.sum()
    interface_length = level_set.interface_quadrature(
        mesh, intorder=3
    ).weights.sum()
    return GeometryConvergenceSample(
        resolution=resolution,
        triangle_count=int(mesh.nelements),
        volume=float(volume),
        volume_absolute_error=abs(float(volume) - exact_volume),
        interface_length=float(interface_length),
        interface_length_absolute_error=abs(
            float(interface_length) - exact_length
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="also write CSV and PNG tutorial results to this directory",
    )
    arguments = parser.parse_args()
    exact_volume, exact_length = reference_geometry()
    print("Curved level-set geometry quadrature convergence")
    print(f"reference negative-region area: {exact_volume:.12e}")
    print(f"reference interface length:     {exact_length:.12e}")
    print(
        "resolution  triangles  volume_abs_error  volume_rate  "
        "interface_abs_error  interface_rate"
    )
    previous: GeometryConvergenceSample | None = None
    samples: list[GeometryConvergenceSample] = []
    for resolution in (8, 16, 32, 64):
        sample = geometry_sample(resolution)
        samples.append(sample)
        volume_rate = (
            np.log2(previous.volume_absolute_error / sample.volume_absolute_error)
            if previous is not None
            else float("nan")
        )
        interface_rate = (
            np.log2(
                previous.interface_length_absolute_error
                / sample.interface_length_absolute_error
            )
            if previous is not None
            else float("nan")
        )
        print(
            f"{sample.resolution:10d}  {sample.triangle_count:9d}  "
            f"{sample.volume_absolute_error:16.8e}  {volume_rate:11.4f}  "
            f"{sample.interface_length_absolute_error:19.8e}  "
            f"{interface_rate:14.4f}"
        )
        previous = sample
    if arguments.output_dir is not None:
        write_tutorial_outputs(arguments.output_dir, samples)


def write_tutorial_outputs(
    output_dir: Path, samples: list[GeometryConvergenceSample]
) -> None:
    """Write reproducible geometry and convergence figures for the tutorial."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "geometry-convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=tuple(GeometryConvergenceSample.__dataclass_fields__),
        )
        writer.writeheader()
        writer.writerows(asdict(sample) for sample in samples)

    resolution = 64
    axis = np.linspace(0.0, 1.0, resolution + 1)
    mesh = skfemntv.MeshTri.init_tensor(axis, axis)
    phi = mesh.p[0] - 0.1 * np.sin(np.pi * mesh.p[1] / 3.0)
    triangulation = mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    figure, axis_plot = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    axis_plot.tricontourf(
        triangulation,
        phi,
        levels=(float(phi.min()), 0.0, float(phi.max())),
        colors=("#2878b5", "#f3f5f7"),
    )
    axis_plot.tricontour(
        triangulation, phi, levels=(0.0,), colors=("#b21f35",), linewidths=2.0
    )
    axis_plot.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
        xlabel="x",
        ylabel="y",
        title="Implicit curved boundary: $\\phi(x,y)=0$",
        aspect="equal",
    )
    axis_plot.legend(
        handles=(
            Patch(facecolor="#2878b5", label="$\\phi<0$ region"),
            Line2D((0,), (0,), color="#b21f35", linewidth=2, label="$\\phi=0$ interface"),
        ),
        loc="upper right",
    )
    figure.savefig(output_dir / "levelset-region.png", dpi=180)
    plt.close(figure)

    exact_volume, exact_length = reference_geometry()
    mesh_sizes = np.asarray([1.0 / sample.resolution for sample in samples])
    volume_errors = np.asarray(
        [sample.volume_absolute_error for sample in samples]
    )
    interface_errors = np.asarray(
        [sample.interface_length_absolute_error for sample in samples]
    )
    figure, axis_plot = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    axis_plot.loglog(mesh_sizes, volume_errors, "o-", label="area error")
    axis_plot.loglog(
        mesh_sizes, interface_errors, "s-", label="interface-length error"
    )
    axis_plot.invert_xaxis()
    axis_plot.set(
        xlabel="mesh size $h$",
        ylabel="absolute error",
        title=(
            f"Cut geometry convergence (area={exact_volume:.5f}, "
            f"length={exact_length:.5f})"
        ),
    )
    axis_plot.grid(True, which="both", alpha=0.25)
    axis_plot.legend()
    figure.savefig(output_dir / "geometry-convergence.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
