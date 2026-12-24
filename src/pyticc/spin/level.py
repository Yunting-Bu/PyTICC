"""Reference to one field-free monomer eigenlevel inside Monomer.blocks."""

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class SpinLevelRef:
    """Identify one field-free fine-structure or hyperfine eigenlevel.

    Members:
        block: zero-based index into Monomer.blocks
        tau: zero-based eigenlevel index within that block
    """

    block: int
    tau: int
