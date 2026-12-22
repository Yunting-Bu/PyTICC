"""Post-processing API for scattering probabilities, ICS, DCS, rates, and S-matrix archives."""

from pyticc.postprocess.adapters import ArchivedFieldScan
from pyticc.postprocess.archive import ArchivedBlock, load_smatrix, save_smatrix
from pyticc.postprocess.dcs import dcs
from pyticc.postprocess.ics import ics
from pyticc.postprocess.probability import probability
from pyticc.postprocess.rate import collision_rate, rate
from pyticc.postprocess.schema import BlockKey, DCSResult, ICSResult, ProbabilityResult, RateResult, StateKey

__all__ = [
    "ArchivedBlock",
    "ArchivedFieldScan",
    "BlockKey",
    "DCSResult",
    "ICSResult",
    "ProbabilityResult",
    "RateResult",
    "StateKey",
    "collision_rate",
    "dcs",
    "ics",
    "load_smatrix",
    "probability",
    "rate",
    "save_smatrix",
]
