"""Total-nuclear-spin configurations and hyperfine coupled-state labels."""

from dataclasses import dataclass
from numbers import Integral

from pyticc.fine_structure.basis import FSState


@dataclass(frozen=True)
class NuclearSpinSpec:
    r"""
    Fixed isotope spins with an optional internal-exchange selection.

    Formula:
        The nuclear basis is |(s_1 s_2) I m_I>, with
        I=|s_1-s_2|,...,s_1+s_2. All angular momenta are dimensionless in
        units of hbar. If exchange_parity is supplied, retain states with

        epsilon (-1)^(s_1+s_2-I) = exchange_parity.

        exchange_parity is the nuclear statistics sign times the electronic
        gerade/ungerade sign. For ground-state H2 it is -1. It must be
        supplied explicitly; equal spins alone do not imply identical nuclei.
        A zero-spin second nucleus represents a single active nuclear spin.

    Members:
        two_spins: tuple[int,int] - twice the two fixed isotope spins
        exchange_parity: int | None - required product above, +/-1; None
            applies no identical-nucleus selection
    """

    two_spins: tuple[int, int]
    exchange_parity: int | None = None

    def __post_init__(self) -> None:
        if len(self.two_spins) != 2 or any(isinstance(s, bool) or not isinstance(s, Integral) or s < 0 for s in self.two_spins):
            raise ValueError("two_spins must contain two nonnegative twice-spin integers")
        if isinstance(self.exchange_parity, bool) or self.exchange_parity not in (None, -1, 1):
            raise ValueError("exchange_parity must be None, -1, or +1")
        if self.exchange_parity is not None and self.two_spins[0] != self.two_spins[1]:
            raise ValueError("Nuclear exchange selection requires equal isotope spins")
        object.__setattr__(self, "two_spins", tuple(int(s) for s in self.two_spins))

    @property
    def two_I_values(self) -> tuple[int, ...]:
        """Return the allowed total nuclear spins as twice-I integers."""
        a, b = self.two_spins
        return tuple(range(abs(a - b), a + b + 1, 2))

    def allows(self, two_I: int, parity: int) -> bool:
        """Return whether a total-I, monomer-epsilon pair survives exchange."""
        if parity not in (-1, 1):
            raise ValueError("Monomer parity epsilon must be -1 or +1")
        if two_I not in self.two_I_values:
            return False
        exponent = (sum(self.two_spins) - two_I) // 2
        return self.exchange_parity is None or parity * (-1) ** exponent == self.exchange_parity


@dataclass(frozen=True, order=True)
class HFSCoupledState:
    r"""
    One existing fine-structure eigenlevel coupled to total nuclear spin.

    Formula:
        Within a fixed-(v,f,epsilon) block, this label represents

        |((v j tau_fs epsilon) I) f m_f>
        = sum_(m_j,m_I) <j m_j,I m_I|f m_f>
          |v j tau_fs epsilon,m_j>|I m_I>.

        m_f is degenerate in zero field and is not stored.

    Members:
        block: int - index of an FSLevelBlock in the supplied FSMonomerBasis
        tau_fs: int - eigenlevel column in that original fine-structure block
        two_I: int - twice the total nuclear spin I
    """

    block: int
    tau_fs: int
    two_I: int


@dataclass(frozen=True, order=True)
class HFSPrimitiveState:
    r"""
    Signed rovibronic primitive coupled to a total nuclear spin.

    Formula:
        The corresponding state is |((v j alpha) I) f m_f>, where
        alpha=(Lambda,S,Sigma,Omega), Omega=Lambda+Sigma. The enclosing
        HFSLevelBlock supplies f and epsilon.

    Members:
        fs_state: FSState - existing signed rovibronic primitive
        two_I: int - twice the total nuclear spin
    """

    fs_state: FSState
    two_I: int
