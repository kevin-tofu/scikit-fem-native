from pathlib import Path
import runpy


def test_separate_field_two_material_nitsche_transmission_converges():
    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "levelset_nitsche_transmission.py"
    )
    solve = runpy.run_path(str(example))["solve"]
    coarse_error, coarse_jump, coarse_asymmetry = solve(8)
    fine_error, fine_jump, fine_asymmetry = solve(16)

    assert fine_error < coarse_error / 3.5
    assert fine_jump < coarse_jump / 3.0
    assert coarse_asymmetry < 2e-13
    assert fine_asymmetry < 2e-13
