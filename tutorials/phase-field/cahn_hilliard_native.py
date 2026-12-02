"""Cahn--Hilliard spinodal decomposition without kktkit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from skfemntv import (
    Basis,
    CahnHilliardAssembler,
    CahnHilliardElementKernel,
    CahnHilliardMaterial,
    DoubleWellPotential,
    ElementTriP1,
    MeshTri,
)

from phase_field_tutorials_shared import (
    lumped_scalar_mass_weights,
    save_field_animation,
    save_field_snapshot,
    solve_cahn_hilliard_path,
    spinodal_initial_phase,
    triangulation_from_mesh,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="final-state PNG")
    parser.add_argument("--animation-output", type=Path, required=True, help="MP4 path")
    parser.add_argument("--subdivisions", type=int, default=40)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--final-time", type=float, default=0.6)
    parser.add_argument("--noise-seed", type=int, default=24)
    args = parser.parse_args()
    if args.subdivisions < 16 or args.steps < 1 or args.final_time <= 0.0:
        parser.error("subdivisions, steps, and final-time must be positive")

    axis = np.linspace(-0.5, 0.5, args.subdivisions + 1)
    mesh = MeshTri.init_tensor(axis, axis)
    basis = Basis(mesh, ElementTriP1(), intorder=4)
    initial_phase = spinodal_initial_phase(
        basis.doflocs, noise_seed=args.noise_seed
    )
    assembler = CahnHilliardAssembler.from_basis(
        basis,
        CahnHilliardElementKernel(
            CahnHilliardMaterial(
                mobility=0.5,
                gradient_energy=0.001,
                potential=DoubleWellPotential(barrier_height=0.5),
            )
        ),
    )
    times = np.linspace(0.0, args.final_time, args.steps + 1)
    history = solve_cahn_hilliard_path(
        assembler,
        initial_phase,
        times,
        absolute_tolerance=1.0e-10,
        relative_tolerance=1.0e-8,
        maximum_iterations=24,
    )
    phases = history.field_histories[0]
    weights = lumped_scalar_mass_weights(basis)
    masses = np.asarray([weights @ phase for phase in phases])
    mass_drift = float(np.max(np.abs(masses - masses[0])))
    triangulation = triangulation_from_mesh(mesh)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_field_snapshot(
        args.output,
        triangulation,
        phases[-1],
        label="Cahn–Hilliard phase concentration",
        cmap="coolwarm",
        value_range=(-1.0, 1.0),
    )
    save_field_animation(
        args.animation_output,
        triangulation,
        history.times,
        (phases,),
        ("phase concentration",),
        cmaps=("coolwarm",),
        value_ranges=((-1.0, 1.0),),
        title="Cahn–Hilliard spinodal decomposition",
    )
    print(
        f"steps={len(history.newton_iterations)} "
        f"newton_iterations={history.newton_iterations} "
        f"mass_drift={mass_drift:.3e} "
        f"phase_range=({min(np.min(value) for value in phases):.3f},"
        f"{max(np.max(value) for value in phases):.3f}) "
        f"animation={args.animation_output}"
    )


if __name__ == "__main__":
    main()
