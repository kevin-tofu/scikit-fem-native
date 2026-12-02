from pathlib import Path
import runpy


def test_paper_sinusoidal_levelset_volume_and_interface_length_converge():
    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "levelset_geometry_convergence.py"
    )
    sample = runpy.run_path(str(example))["geometry_sample"]
    coarse = sample(8)
    medium = sample(16)
    fine = sample(32)

    assert medium.volume_absolute_error < coarse.volume_absolute_error / 3.5
    assert fine.volume_absolute_error < medium.volume_absolute_error / 3.5
    assert (
        medium.interface_length_absolute_error
        < coarse.interface_length_absolute_error / 3.5
    )
    assert (
        fine.interface_length_absolute_error
        < medium.interface_length_absolute_error / 3.5
    )
