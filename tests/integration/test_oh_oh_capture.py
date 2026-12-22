"""Check the OH–OH field scan and capture boundary."""

import numpy as np

import pyticc as ticc
from example.OHOH_2Pi_electric import python_run as oh


def test_oh_oh_elastic_scan() -> None:
    """Check the scan grid and elastic cross sections at two peaks and a valley."""
    assert len(oh.FIELDS) == 115 and oh.FIELDS[0] == 0 and oh.FIELDS[-1] == 10
    assert np.all(np.diff(oh.FIELDS) > 0)
    fields = (1.27, 3.85, 6.05, 10.0)
    assert set(fields).issubset(oh.FIELDS)
    scan = oh.run_field_scan(fields)
    toml = ticc.run(source=oh.ROOT / "parameter/input.toml")
    assert scan.energy_mode == "collision"
    for point, reference in zip(scan, toml, strict=True):
        assert point.incident_channel == reference.incident_channel
        np.testing.assert_allclose(point.result.Smat[0], reference.result.Smat[0], atol=1e-9, rtol=0)
    initial = {"m_X": 2, "alpha_X": 1, "m_Y": 2, "alpha_Y": 1}
    elastic = ticc.postprocess.ics(scan, initial=initial, final=initial, unit="A2")
    np.testing.assert_allclose(elastic.collision_energies_au / ticc.K2AU, 1e-4, rtol=1e-9, atol=0)
    expected = [6.029908384350e-11, 1.535873925734e-11, 5.685162812639e-11, 1.516801856211e-11]
    np.testing.assert_allclose(elastic.values[:, 0, 0] * 1e-16, expected, rtol=1e-6, atol=0)

    # Reuse the 10 kV/cm point to check capture from the stretched s wave.
    point = scan[-1]
    S = point.result.Smat[0]
    opened = point.result.open_channel_indices[0]
    column = np.flatnonzero(opened == point.incident_channel).item()
    assert 0.06 < 1 - np.sum(abs(S[:, column]) ** 2) < 0.07
    assert np.linalg.svd(S, compute_uv=False).max() <= 1.0 + 1e-10
