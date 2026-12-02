"""Anisotropic solidification with latent heat, without kktkit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from skfemntv import (
    Basis,
    ElementQuad1,
    MeshQuad,
    SolidificationAssembler,
    SolidificationElementKernel,
    SolidificationMaterial,
)

from phase_field_tutorials_shared import (
    save_field_animation,
    save_field_snapshot,
    solve_solidification_path,
    triangulation_from_mesh,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="final-phase PNG")
    parser.add_argument("--animation-output", type=Path, required=True, help="MP4 path")
    parser.add_argument("--subdivisions", type=int, default=48)
    parser.add_argument("--domain-length", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--final-time", type=float, default=0.06)
    parser.add_argument("--noise-seed", type=int, default=20261125)
    args = parser.parse_args()
    if (
        args.subdivisions < 16
        or args.steps < 1
        or args.domain_length <= 0.0
        or args.final_time <= 0.0
    ):
        parser.error("mesh size, steps, domain length, and final-time must be positive")

    axis = np.linspace(0.0, args.domain_length, args.subdivisions + 1)
    mesh = MeshQuad.init_tensor(axis, axis)
    basis = Basis(mesh, ElementQuad1(), intorder=4)
    material = SolidificationMaterial(
        relaxation_time=3.0e-4,
        interface_width=0.01,
        anisotropy_strength=0.04,
        undercooling_amplitude=0.9,
        undercooling_sensitivity=10.0,
        equilibrium_temperature=1.0,
        latent_heat=1.6,
        volumetric_heat_capacity=1.0,
        thermal_conductivity=1.0,
        anisotropy_order=6,
        crystal_orientation=np.pi / 2.0,
        interface_noise_amplitude=0.02,
    )
    assembler = SolidificationAssembler.from_basis(
        basis, SolidificationElementKernel(material)
    )
    center = np.full(2, 0.5 * args.domain_length)
    radius = np.linalg.norm(basis.doflocs - center[:, None], axis=0)
    seed_radius = np.sqrt(20.0) * args.domain_length / args.subdivisions
    initial_phase = (radius < seed_radius).astype(np.float64)
    initial_temperature = np.zeros(basis.N)
    times = np.linspace(0.0, args.final_time, args.steps + 1)
    history = solve_solidification_path(
        assembler,
        initial_phase,
        initial_temperature,
        times,
        noise_seed=args.noise_seed,
        absolute_tolerance=1.0e-9,
        relative_tolerance=1.0e-8,
        maximum_iterations=25,
    )
    phases, temperatures = history.field_histories
    triangulation = triangulation_from_mesh(mesh)
    temperature_limits = (
        float(min(np.min(value) for value in temperatures)),
        float(max(np.max(value) for value in temperatures)),
    )
    if temperature_limits[1] - temperature_limits[0] < 1.0e-12:
        temperature_limits = (temperature_limits[0], temperature_limits[0] + 1.0e-12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_field_snapshot(
        args.output,
        triangulation,
        phases[-1],
        label="solid fraction",
        cmap="magma",
        value_range=(0.0, 1.0),
    )
    save_field_animation(
        args.animation_output,
        triangulation,
        history.times,
        (phases, temperatures),
        ("solid fraction", "temperature change"),
        cmaps=("magma", "coolwarm"),
        value_ranges=((0.0, 1.0), temperature_limits),
        title="Six-fold anisotropic solidification",
    )
    print(
        f"steps={len(history.newton_iterations)} "
        f"newton_iterations={history.newton_iterations} "
        f"phase_range=({min(np.min(value) for value in phases):.3f},"
        f"{max(np.max(value) for value in phases):.3f}) "
        f"temperature_range={temperature_limits} "
        f"animation={args.animation_output}"
    )


if __name__ == "__main__":
    main()
