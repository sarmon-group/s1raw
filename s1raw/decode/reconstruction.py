"""Sample value reconstruction from (sign, magnitude code) -- spec sections
4.3 ("Decoding of Data Format Type C") and 4.4 ("...Type D"), using the
Annex 5.2 tables (Simple Reconstruction parameters, NRL, Sigma Factors)."""
from __future__ import annotations

from s1raw.constants import (
    BAQ_RECON_PARAMS,
    FDBAQ_RECON_PARAMS,
    NRL_COLUMN_INDEX,
    NRL_TABLE,
    SF_TABLE,
    SIMPLE_RECON_COLUMN_INDEX,
    SIMPLE_RECON_TABLE,
)


def _reconstruct(sign: int, mcode: int, thidx: int, simple_threshold: int, max_mcode: int,
                  nrl_column: str, simple_column: str) -> float:
    magnitude: float
    if thidx <= simple_threshold:
        if mcode < max_mcode:
            magnitude = float(mcode)
        else:
            magnitude = SIMPLE_RECON_TABLE[thidx, SIMPLE_RECON_COLUMN_INDEX[simple_column]]
    else:
        magnitude = (
            NRL_TABLE[mcode, NRL_COLUMN_INDEX[nrl_column]] * SF_TABLE[thidx]
        )
    return -magnitude if sign else magnitude


def reconstruct_baq(sign: int, mcode: int, baq_mode: int, thidx: int) -> float:
    """BAQ (3/4/5-bit) sample value reconstruction (section 4.3)."""
    simple_threshold, max_mcode, nrl_column, simple_column = BAQ_RECON_PARAMS[baq_mode]
    return _reconstruct(sign, mcode, thidx, simple_threshold, max_mcode, nrl_column, simple_column)


def reconstruct_fdbaq(sign: int, mcode: int, brc: int, thidx: int) -> float:
    """FDBAQ sample value reconstruction (section 4.4), keyed by Bit Rate Code."""
    simple_threshold, max_mcode, nrl_column, simple_column = FDBAQ_RECON_PARAMS[brc]
    return _reconstruct(sign, mcode, thidx, simple_threshold, max_mcode, nrl_column, simple_column)
