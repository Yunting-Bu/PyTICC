"""Basis identifiers and tensor ranks shared by the parser, guide and numerical kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyticc.spin.monomer import SpinMonomerBasis

BASES = {"HundCaseA": "hund_a", "Atom_FS": "atom_fs", "Atom_HFS": "atom_hfs", "HundCaseA_HFS": "diatom_hfs"}
PAIRS = {}
for x, y in (("atom", "atom"), ("atom", "diatom"), ("diatom", "diatom"), ("diatom", "atom")):
    for level in ("FS", "HFS"):
        key = f"{x}_{y}_{level.lower()}"
        BASES[f"{x.title()}{y.title()}_{level}"] = key
        PAIRS[key] = (x, y)

ATOM = {"orbital": 1, "spin": 1, "total_j": 1, "quadrupole": 2}
DIATOM = {"orbital": 1, "spin": 1, "rotation": 1, "spin_dipole": 1, "spin_dipole_offdiag": 1, "axis": 2, "quadrupole_offdiag": 2}
NUCLEAR = {"I1": 1, "I2": 1, "Q1": 2, "Q2": 2}


def channel_id(left: SpinMonomerBasis, right: SpinMonomerBasis) -> str:
    """Return the ordered channel identifier. One nuclear-spin basis suffices for HFS."""
    level = "hfs" if left.has_nuclear_spin or right.has_nuclear_spin else "fs"
    return f"{left.kind}_{right.kind}_{level}"


def pair_rank(basis: str, tensor: str) -> int:
    """Return the rank of a supported tensor on X or Y, or zero for an unavailable tensor."""
    side, _, name = tensor.partition(".")
    if side not in ("X", "Y"):
        return 0
    atom = PAIRS[basis][side == "Y"] == "atom"
    if basis.endswith("_hfs"):
        if name == "total_f":
            return 1
        if name in NUCLEAR and (not atom or name.endswith("1")):
            return NUCLEAR[name]
    return (ATOM if atom else DIATOM).get(name, 0)
