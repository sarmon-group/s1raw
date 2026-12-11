"""Sample value reconstruction from (sign, magnitude code).

TODO: not implemented yet. Will combine the Annex 5.2 tables (simple
reconstruction parameters, normalised reconstruction levels, sigma
factors) once constants.py carries them.
"""
from __future__ import annotations


def reconstruct_baq(sign: int, mcode: int, baq_mode: int, thidx: int) -> float:
    """BAQ (3/4/5-bit) sample value reconstruction."""
    raise NotImplementedError


def reconstruct_fdbaq(sign: int, mcode: int, brc: int, thidx: int) -> float:
    """FDBAQ sample value reconstruction, keyed by Bit Rate Code."""
    raise NotImplementedError
