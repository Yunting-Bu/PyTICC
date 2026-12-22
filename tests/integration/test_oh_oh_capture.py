"""Compare the capture S matrices at two matching distances."""

import numpy as np

from example.OHOH_2Pi_electric.python_run import run


def test_oh_oh_capture_matching() -> None:
    """Check the matching radius and loss of incoming flux."""
    result = run()
    extended = run(extend=True)
    for channels, extended_channels, S, S_extended in zip(
        result.open_channel_indices, extended.open_channel_indices, result.Smat, extended.Smat, strict=True
    ):
        np.testing.assert_array_equal(channels, extended_channels)
        np.testing.assert_allclose(S, S_extended, atol=1e-5, rtol=0.0)
        singular_values = np.linalg.svd(S, compute_uv=False)
        assert np.all(singular_values <= 1.0 + 1e-10) and np.min(singular_values) < 1.0 - 1e-4
