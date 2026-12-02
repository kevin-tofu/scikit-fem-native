from pathlib import Path
import runpy

import numpy as np

EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "dg_interface_resistance.py"
)


def test_dg_finite_interface_resistance_matches_exact_layered_solution():
    solve_heat_resistance = runpy.run_path(str(EXAMPLE))["solve_heat_resistance"]
    for resolution in (4, 8):
        result, _ = solve_heat_resistance(resolution)
        assert result.relative_l2_temperature_error < 1.0e-10
        np.testing.assert_allclose(
            result.recovered_flux_lower, result.exact_flux, atol=1.0e-11
        )
        np.testing.assert_allclose(
            result.recovered_flux_upper, result.exact_flux, atol=1.0e-11
        )
        np.testing.assert_allclose(
            result.recovered_temperature_jump,
            result.exact_temperature_jump,
            atol=1.0e-11,
        )
