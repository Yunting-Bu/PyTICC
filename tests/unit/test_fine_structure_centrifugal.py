import numpy as np

from pyticc.basis.podvr import VibPODVR
from pyticc.match.asymptotic import get_Bmat_spin_BF_to_SF
from pyticc.spin import (
    FSConstants,
    build_diatom_fs_basis,
    build_spin_channels,
    build_spin_monomer,
    prepare_structureless_atom,
)


def test_half_integer_parity_boundary_produces_integral_orbital_angular_momentum() -> None:
    vib = VibPODVR(np.array([2.0]), np.array([0.0]), np.ones((1, 1)))
    diatom_fs = build_diatom_fs_basis(vib, (1, 3), 2, 1, FSConstants())
    diatom = build_spin_monomer(diatom_fs)
    atom = prepare_structureless_atom()
    basis = build_spin_channels(atom, diatom, two_J=1, system_parity=1)

    _, orbital_angular_momenta = get_Bmat_spin_BF_to_SF(basis)

    for channel, orbital_angular_momentum in zip(basis, orbital_angular_momenta, strict=True):
        block = diatom.blocks[channel.block_Y]
        expected = 0 if (block.two_f, block.parity) == (1, 1) else 1 if block.parity == -1 else 2
        assert orbital_angular_momentum == expected
