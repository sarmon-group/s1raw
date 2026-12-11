"""Huffman decoding of FDBAQ sample magnitude codes.

TODO: not implemented yet. The plan is to support the five Bit Rate
Codes (BRC 0-4) defined in spec figures 4-7 .. 4-11.
"""
from __future__ import annotations

from s1raw.bitstream import BitReader


def decode_mcode(reader: BitReader, k: int) -> int:
    """Decode one Huffman magnitude code (sign bit already consumed)."""
    raise NotImplementedError
