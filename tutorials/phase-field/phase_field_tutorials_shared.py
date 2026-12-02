"""Small solver and plotting helpers shared by phase-field tutorials.

This module intentionally lives under ``tutorials``. It demonstrates how to
drive the public skfemntv assemblers with SciPy without adding a runtime
dependency on kktkit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import bmat
from scipy.sparse.linalg import MatrixRankWarning, spsolve
import warnings


@dataclass(frozen=True)
class NativeTransientHistory:
    times: tuple[float, ...]
    field_histories: tuple[tuple[NDArray[np.float64], ...], ...]
    newton_iterations: tuple[int, ...]


def solve_block_newton_step(
    evaluate: Callable[[tuple[NDArray[np.float64], ...]], object],
    initial_fields: Sequence[NDArray[np.float64]],
    residual_names: Sequence[str],
    tangent_names: Sequence[Sequence[str]],
    *,
    absolute_tolerance: float = 1.0e-10,
    relative_tolerance: float = 1.0e-8,
    maximum_iterations: int = 25,
) -> tuple[tuple[NDArray[np.float64], ...], int, float]:
    """Solve one tutorial-sized nonlinear block system with damped Newton."""
    fields = tuple(np.asarray(field, dtype=np.float64).copy() for field in initial_fields)
    if not fields or len(fields) != len(residual_names):
        raise ValueError("fields and residual names must have the same nonzero length")
    if len(tangent_names) != len(fields) or any(
        len(row) != len(fields) for row in tangent_names
    ):
        raise ValueError("tangent_names must describe a square field-block matrix")
    if any(field.ndim != 1 or not np.all(np.isfinite(field)) for field in fields):
        raise ValueError("initial fields must be finite vectors")
    if absolute_tolerance < 0.0 or relative_tolerance <= 0.0:
        raise ValueError("Newton tolerances must be nonnegative/positive")

    sizes = tuple(field.size for field in fields)
    initial_norm: float | None = None
    for iteration in range(maximum_iterations + 1):
        evaluation = evaluate(fields)
        residuals = tuple(
            np.asarray(getattr(evaluation, name), dtype=np.float64)
            for name in residual_names
        )
        if tuple(value.size for value in residuals) != sizes:
            raise ValueError("assembled residual sizes do not match field sizes")
        residual_vector = np.concatenate(residuals)
        residual_norm = float(np.linalg.norm(residual_vector))
        if not np.isfinite(residual_norm):
            raise RuntimeError("non-finite nonlinear residual")
        if initial_norm is None:
            initial_norm = max(residual_norm, np.finfo(float).tiny)
        if (
            residual_norm <= absolute_tolerance
            or residual_norm / initial_norm <= relative_tolerance
        ):
            return fields, iteration, residual_norm
        if iteration == maximum_iterations:
            break

        jacobian = bmat(
            [
                [getattr(evaluation, name) for name in row]
                for row in tangent_names
            ],
            format="csr",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            correction = np.asarray(spsolve(jacobian, -residual_vector))
        if correction.shape != residual_vector.shape or not np.all(np.isfinite(correction)):
            raise RuntimeError("Newton linear solve returned a non-finite correction")
        field_corrections = tuple(
            correction[start:end]
            for start, end in zip(
                np.cumsum((0, *sizes[:-1])), np.cumsum(sizes), strict=True
            )
        )

        accepted = False
        step = 1.0
        for _ in range(12):
            trial_fields = tuple(
                field + step * delta
                for field, delta in zip(fields, field_corrections, strict=True)
            )
            trial_evaluation = evaluate(trial_fields)
            trial_residual = np.concatenate(
                tuple(
                    np.asarray(getattr(trial_evaluation, name), dtype=np.float64)
                    for name in residual_names
                )
            )
            trial_norm = float(np.linalg.norm(trial_residual))
            if np.isfinite(trial_norm) and trial_norm < residual_norm:
                fields = trial_fields
                accepted = True
                break
            step *= 0.5
        if not accepted:
            raise RuntimeError(
                f"Newton line search failed at iteration {iteration + 1}; "
                f"residual={residual_norm:.3e}"
            )
    raise RuntimeError(
        f"Newton did not converge in {maximum_iterations} iterations; "
        f"residual={residual_norm:.3e}"
    )


def solve_cahn_hilliard_path(
    assembler: object,
    initial_phase: NDArray[np.float64],
    times: Sequence[float],
    *,
    initial_chemical_potential: NDArray[np.float64] | None = None,
    absolute_tolerance: float = 1.0e-10,
    relative_tolerance: float = 1.0e-8,
    maximum_iterations: int = 25,
) -> NativeTransientHistory:
    """Backward-Euler CH path using only CahnHilliardAssembler and SciPy."""
    time_values = _checked_times(times)
    phase = _checked_field(initial_phase, int(assembler.dof_count), "initial_phase")
    chemical_potential = (
        np.zeros_like(phase)
        if initial_chemical_potential is None
        else _checked_field(
            initial_chemical_potential,
            int(assembler.dof_count),
            "initial_chemical_potential",
        )
    )
    phase_history = [phase.copy()]
    potential_history = [chemical_potential.copy()]
    iterations: list[int] = []
    for start, end in zip(time_values[:-1], time_values[1:], strict=True):
        old_phase = phase.copy()
        dt = float(end - start)

        def evaluate(fields):
            return assembler.evaluate(
                fields[0], fields[1], old_phase, time_step=dt
            )

        fields, count, _ = solve_block_newton_step(
            evaluate,
            (phase, chemical_potential),
            ("phase_residual", "chemical_potential_residual"),
            (
                ("phase_phase_tangent", "phase_chemical_potential_tangent"),
                (
                    "chemical_potential_phase_tangent",
                    "chemical_potential_chemical_potential_tangent",
                ),
            ),
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            maximum_iterations=maximum_iterations,
        )
        phase, chemical_potential = fields
        iterations.append(count)
        phase_history.append(phase.copy())
        potential_history.append(chemical_potential.copy())
    return NativeTransientHistory(
        times=tuple(float(value) for value in time_values),
        field_histories=(tuple(phase_history), tuple(potential_history)),
        newton_iterations=tuple(iterations),
    )


def solve_solidification_path(
    assembler: object,
    initial_phase: NDArray[np.float64],
    initial_temperature: NDArray[np.float64],
    times: Sequence[float],
    *,
    noise_seed: int = 0,
    absolute_tolerance: float = 1.0e-9,
    relative_tolerance: float = 1.0e-8,
    maximum_iterations: int = 25,
) -> NativeTransientHistory:
    """Backward-Euler phase/temperature path using the native assembler."""
    time_values = _checked_times(times)
    size = int(assembler.dof_count)
    phase = _checked_field(initial_phase, size, "initial_phase")
    temperature = _checked_field(initial_temperature, size, "initial_temperature")
    rng = np.random.default_rng(noise_seed)
    noise_amplitude = assembler.kernel.material.interface_noise_amplitude
    phase_history = [phase.copy()]
    temperature_history = [temperature.copy()]
    iterations: list[int] = []
    for start, end in zip(time_values[:-1], time_values[1:], strict=True):
        old_phase = phase.copy()
        old_temperature = temperature.copy()
        dt = float(end - start)
        phase_noise = (
            rng.uniform(-0.5, 0.5, size=assembler.element_count)
            if noise_amplitude > 0.0
            else np.zeros(assembler.element_count)
        )

        def evaluate(fields):
            return assembler.evaluate(
                fields[0],
                fields[1],
                old_phase,
                old_temperature,
                time_step=dt,
                phase_noise=phase_noise,
            )

        fields, count, _ = solve_block_newton_step(
            evaluate,
            (phase, temperature),
            ("phase_residual", "temperature_residual"),
            (
                ("phase_phase_tangent", "phase_temperature_tangent"),
                ("temperature_phase_tangent", "temperature_temperature_tangent"),
            ),
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            maximum_iterations=maximum_iterations,
        )
        phase, temperature = fields
        iterations.append(count)
        phase_history.append(phase.copy())
        temperature_history.append(temperature.copy())
    return NativeTransientHistory(
        times=tuple(float(value) for value in time_values),
        field_histories=(tuple(phase_history), tuple(temperature_history)),
        newton_iterations=tuple(iterations),
    )


def triangulation_from_mesh(mesh: object) -> mtri.Triangulation:
    """Triangulate triangular or quadrilateral tutorial meshes for plotting."""
    points = np.asarray(mesh.p, dtype=np.float64)
    cells = np.asarray(mesh.t, dtype=np.int64).T
    if cells.shape[1] == 3:
        triangles = cells
    elif cells.shape[1] == 4:
        triangles = np.concatenate(
            (cells[:, (0, 1, 2)], cells[:, (0, 2, 3)]), axis=0
        )
    else:
        raise ValueError("tutorial plotting supports triangle and quadrilateral cells")
    return mtri.Triangulation(points[0], points[1], triangles)


def lumped_scalar_mass_weights(basis: object) -> NDArray[np.float64]:
    """Build nodal integration weights for conservation diagnostics."""
    dofs = np.asarray(basis.element_dofs, dtype=np.int64).T
    local_integrals = np.einsum(
        "eqn,eq->en", basis.tabulated_shape, basis.dx, optimize=True
    )
    weights = np.zeros(int(basis.N), dtype=np.float64)
    np.add.at(weights, dofs.reshape(-1), local_integrals.reshape(-1))
    return weights


def spinodal_initial_phase(
    doflocs: NDArray[np.float64], *, mean: float = 0.12, amplitude: float = 0.32,
    noise_seed: int = 24,
) -> NDArray[np.float64]:
    """Create a reproducible smooth, low-wave-number spinodal perturbation."""
    coordinates = np.asarray(doflocs, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[0] != 2:
        raise ValueError("spinodal seed requires two-dimensional DOF coordinates")
    rng = np.random.default_rng(noise_seed)
    perturbation = np.zeros(coordinates.shape[1], dtype=np.float64)
    for kx in range(1, 5):
        for ky in range(1, 5):
            shift = rng.uniform(0.0, 2.0 * np.pi)
            perturbation += rng.normal() * np.cos(
                2.0 * np.pi * (kx * coordinates[0] + ky * coordinates[1]) + shift
            )
    perturbation /= np.std(perturbation)
    return mean + amplitude * perturbation


def save_field_animation(
    path: Path,
    triangulation: mtri.Triangulation,
    times: Sequence[float],
    field_histories: Sequence[Sequence[NDArray[np.float64]]],
    field_labels: Sequence[str],
    *,
    cmaps: Sequence[str] | None = None,
    value_ranges: Sequence[tuple[float | None, float | None]] | None = None,
    fps: int = 12,
    duration_seconds: float = 10.0,
    title: str = "Phase-field tutorial",
) -> None:
    """Write one- or multi-field MP4/GIF animations for both packages."""
    time_values = _checked_times(times)
    histories = tuple(np.asarray(history, dtype=np.float64) for history in field_histories)
    if not histories or len(histories) != len(field_labels):
        raise ValueError("provide one label for every nonempty field history")
    if any(history.shape[0] != time_values.size for history in histories):
        raise ValueError("each history must have one state per time value")
    if fps < 1 or duration_seconds <= 0.0:
        raise ValueError("fps and duration_seconds must be positive")
    colors = tuple(cmaps or ("coolwarm",) * len(histories))
    ranges = tuple(value_ranges or ((None, None),) * len(histories))
    if len(colors) != len(histories) or len(ranges) != len(histories):
        raise ValueError("plot styles must match the number of fields")

    suffix = path.suffix.lower()
    if suffix == ".mp4":
        if not writers.is_available("ffmpeg"):
            raise RuntimeError("MP4 output requires FFmpeg")
        writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=1800)
    elif suffix == ".gif":
        writer = PillowWriter(fps=fps)
    else:
        raise ValueError("animation output must use .mp4 or .gif")

    frame_count = int(round(fps * duration_seconds))
    frame_times = np.linspace(time_values[0], time_values[-1], frame_count)
    interpolated = tuple(
        _interpolate(time_values, history, frame_times) for history in histories
    )
    figure, axes = plt.subplots(
        1, len(histories), figsize=(5.3 * len(histories), 4.8),
        squeeze=False, constrained_layout=True,
    )
    artists = []
    for axis, history, label, cmap, value_range in zip(
        axes[0], interpolated, field_labels, colors, ranges, strict=True
    ):
        vmin, vmax = value_range
        artist = axis.tripcolor(
            triangulation,
            history[0],
            shading="gouraud",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        figure.colorbar(artist, ax=axis, label=label)
        axis.set_title(label)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        artists.append(artist)
    time_label = figure.suptitle("")

    def update(frame: int):
        for artist, history in zip(artists, interpolated, strict=True):
            artist.set_array(history[frame])
        time_label.set_text(f"{title}  |  t = {frame_times[frame]:.4f}")
        return (*artists, time_label)

    movie = FuncAnimation(
        figure, update, frames=frame_count, interval=1000.0 / fps, blit=False
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    movie.save(path, writer=writer, dpi=120)
    plt.close(figure)


def save_field_snapshot(
    path: Path,
    triangulation: mtri.Triangulation,
    values: NDArray[np.float64],
    *,
    label: str,
    cmap: str = "coolwarm",
    value_range: tuple[float | None, float | None] = (None, None),
) -> None:
    """Write a thumbnail with the same field scale as its animation."""
    figure, axis = plt.subplots(figsize=(6.2, 5.4), constrained_layout=True)
    artist = axis.tripcolor(
        triangulation,
        values,
        shading="gouraud",
        cmap=cmap,
        vmin=value_range[0],
        vmax=value_range[1],
    )
    figure.colorbar(artist, ax=axis, label=label)
    axis.set_title(label)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _interpolate(
    times: NDArray[np.float64],
    history: NDArray[np.float64],
    target_times: NDArray[np.float64],
) -> NDArray[np.float64]:
    right = np.searchsorted(times, target_times, side="right")
    right = np.clip(right, 1, times.size - 1)
    left = right - 1
    weight = (target_times - times[left]) / (times[right] - times[left])
    return history[left] + weight[:, None] * (history[right] - history[left])


def _checked_field(values: NDArray[np.float64], size: int, name: str) -> NDArray[np.float64]:
    field = np.asarray(values, dtype=np.float64)
    if field.shape != (size,) or not np.all(np.isfinite(field)):
        raise ValueError(f"{name} must be a finite vector with shape ({size},)")
    return field.copy()


def _checked_times(values: Sequence[float]) -> NDArray[np.float64]:
    times = np.asarray(tuple(values), dtype=np.float64)
    if (
        times.ndim != 1
        or times.size < 2
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0.0)
    ):
        raise ValueError("times must contain at least two finite increasing values")
    return times
