"""Adapt the external Yu H2O-H2 surface and the reference monomer potentials."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import pyticc as ticc


def h2_potential(r: np.ndarray) -> np.ndarray:
    """Evaluate the reference extended-Rydberg H2 monomer potential in Hartree."""
    distance = np.asarray(r, dtype=np.float64) * ticc.AU2ANG
    displacement = distance - 0.7414
    energy_ev = -4.747 * (1.0 + 3.961 * displacement + 4.064 * displacement**2 + 3.574 * displacement**3) * np.exp(-3.961 * displacement)
    return (energy_ev + 4.747) * 0.036749322480854656


def h2o_radau_potential(
    total_pes: ticc.TotalPES,
    masses: tuple[float, float, float],
    coordinates: np.ndarray,
) -> np.ndarray:
    """Evaluate the reference H2O PES from corrected Radau coordinates."""
    cartesian = ticc.radau_triatom_cartesian(coordinates=coordinates, masses=masses)
    bonds = np.stack(
        (
            np.linalg.norm(cartesian[0] - cartesian[1], axis=0),
            np.linalg.norm(cartesian[1] - cartesian[2], axis=0),
            np.linalg.norm(cartesian[2] - cartesian[0], axis=0),
        )
    )
    return total_pes(bonds=bonds)


def _network_source(source: Path, target: Path) -> None:
    """Extract only the stand-alone Yu routines called by the two fitted networks."""
    text = source.read_text()
    routines = []
    for name in ("nnfit_1", "nnfit_2", "nsim", "nsimx", "bemsav", "evmono", "evpoly"):
        match = re.search(rf"(?ims)^[ \t]*subroutine\s+{name}\b.*?^[ \t]*end\s+subroutine\b[^\n]*", text)
        if match is None:
            raise ValueError(f"Missing Yu subroutine {name} in {source}")
        routines.append(match.group())
    target.write_text("\n".join(routines) + "\n")


def load_interaction(pes_root: Path, masses: tuple[float, ...]) -> ticc.PESWrapper:
    """Convert from H,O,H,H,H to the Yu ordering H,H,O,H,H."""
    example_root = Path(__file__).parent
    short_range = pes_root / "PES" / "h2oh2_shortrange_Yu"
    long_range = pes_root / "PES" / "h2oh2_longrange_Yu"

    # Compile only the routines used by the Cartesian grid wrapper.
    with TemporaryDirectory() as directory:
        network = Path(directory) / "yu_network.f90"
        _network_source(source=short_range / "h2h2o_nnpes.f90", target=network)
        return ticc.load_fortran_triatom_diatom_cartesian_pes(
            sources=(
                short_range / "h2h2o_coordinates.f",
                network,
                long_range / "spl.f",
                long_range / "long_interactions.f",
                long_range / "get_mult_polar_disp.f",
            ),
            wrapper=example_root / "pyticc_wrapper.f90",
            masses=masses,
            atom_order=(3, 4, 1, 0, 2),
            energy_scale=ticc.CM2AU,
            workdir=pes_root,
            lapack=True,
        )
