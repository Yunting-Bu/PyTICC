"""Coordinate and result contracts for triatomic potential surfaces."""

import numpy as np
import pytest

import pyticc as ticc


@pytest.mark.parametrize("embedding", ["bisector_z", "bisector_x", "jacobi_z"])
def test_triatom_coordinates_and_cartesian_interaction(embedding: str) -> None:
    masses = (1.0, 16.0, 1.0, 1.0, 1.0)
    q = np.array([[2.86, 1.11, np.pi / 2, 0.0, 0.0, 1.4, 0.0, 0.0]]).T
    if embedding == "jacobi_z":
        abc = ticc.jacobi_triatom_cartesian(coordinates=q[:3], masses=masses[:3])
    else:
        abc = ticc.radau_triatom_cartesian(coordinates=q[:3], masses=masses[:3], embedding=embedding)

    def surface(xyz: np.ndarray) -> np.ndarray:
        assert xyz.shape == (5, 3, 1)
        np.testing.assert_allclose(xyz[2:], abc, atol=1e-14)
        np.testing.assert_allclose(xyz[:2, 2, 0], [6.3, 7.7])
        return np.array([0.25])

    pes = ticc.as_triatom_diatom_cartesian_pes(cartesian_interaction=surface, masses=masses, embedding=embedding, atom_order=(3, 4, 0, 1, 2))
    np.testing.assert_allclose(pes.interaction(7.0, q), [0.25])
    with pytest.raises(ValueError, match="shape"):
        pes.interaction(7.0, abc)


def test_cartesian_pes_requires_one_energy_per_geometry() -> None:
    pes = ticc.as_triatom_diatom_cartesian_pes(cartesian_interaction=lambda xyz: np.zeros((1, xyz.shape[-1])), masses=(1, 16, 1, 1, 1))
    with pytest.raises(ValueError, match="Cartesian interaction returned shape"):
        pes.interaction(7.0, np.ones((8, 2)))


def test_triatom_monomer_only_accepts_vector_energies() -> None:
    def potential(q: np.ndarray) -> np.ndarray:
        assert q.ndim == 2 and q.shape[0] == 3
        return np.zeros((q.shape[1], 1))

    with pytest.raises(ValueError, match="Triatom potential returned shape"):
        ticc.prepare_Triatom(
            potential=potential,
            r=((1.2, 2.8), (1.2, 2.8)),
            n_dvr=(8, 8),
            n_podvr=(1, 1),
            vmax=(0, 0),
            masses=(1, 16, 1),
            equilibrium=(1.8, 1.8, 1.83),
            n_theta=6,
            j1max=1,
            j2max=0,
            tmax=0,
        )


def test_cartesian_fortran_loader_rejects_removed_argument() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'legacy'"):
        ticc.load_fortran_triatom_diatom_cartesian_pes(sources=(), masses=(1, 16, 1, 1, 1), legacy=True)
