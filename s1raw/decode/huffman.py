"""Huffman decoding of FDBAQ sample codes (spec section 4.4, Fig. 4-6 .. 4-11).

Four of the five Huffman trees (BRC = 0, 1, 2, 3, with k = 4, 5, 7, 10
magnitude levels) share a "comma code" structure, confirmed node-by-node
against Fig. 4-7 .. Fig. 4-10: magnitude code m < k-1 is encoded as m ones
followed by a terminating zero; the single largest magnitude code k-1 is
encoded as k-1 ones with *no* terminator.

BRC = 4 (k=16, Fig. 4-11) is NOT a comma code -- its worst-case codeword
is only 9 bits (a pure comma code would need 15), via a more balanced
tree. Traced from a high-resolution render of Fig. 4-11 and verified
against the Kraft equality (sum of 2**-length over all 16 codewords is
exactly 1.0):

    mcode:   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
    length:  2   3   3   3   3   4   4   4   5   6   8   8   9   9   9   9
"""
from __future__ import annotations

from s1raw.bitstream import BitReader
from s1raw.constants import K_BY_BRC


def _decode_mcode_brc4(reader: BitReader) -> int:
    if reader.read_bit() == 0:  # "0..."
        if reader.read_bit() == 0:
            return 0  # "00"
        return 1 if reader.read_bit() == 0 else 2  # "010" / "011"
    # "1..."
    if reader.read_bit() == 0:
        return 3 if reader.read_bit() == 0 else 4  # "100" / "101"
    # "11..."
    if reader.read_bit() == 0:
        return 5 if reader.read_bit() == 0 else 6  # "1100" / "1101"
    # "111..."
    if reader.read_bit() == 0:
        return 7  # "1110"
    # "1111..."
    if reader.read_bit() == 0:
        return 8  # "11110"
    # "11111..."
    if reader.read_bit() == 0:
        return 9  # "111110"
    # "111111..."
    if reader.read_bit() == 0:
        return 10 if reader.read_bit() == 0 else 11  # "11111100" / "11111101"
    # "1111111..."
    if reader.read_bit() == 0:
        return 12 if reader.read_bit() == 0 else 13  # "111111100" / "111111101"
    # "11111111..."
    return 14 if reader.read_bit() == 0 else 15  # "111111110" / "111111111"


def decode_mcode(reader: BitReader, k: int) -> int:
    """Decode one Huffman magnitude code (sign bit must already be
    consumed by the caller) for a BRC with `k` quantisation levels."""
    if k == 16:
        return _decode_mcode_brc4(reader)
    for m in range(k - 1):
        if reader.read_bit() == 0:
            return m
    return k - 1


def decode_scode(reader: BitReader, brc: int) -> tuple[int, int]:
    """Decode one (sign, magnitude-code) pair for FDBAQ bit rate code `brc`."""
    sign = reader.read_bit()
    mcode = decode_mcode(reader, K_BY_BRC[brc])
    return sign, mcode


def decode_baq_scode(reader: BitReader, baq_mode: int) -> tuple[int, int]:
    """Decode one (sign, magnitude-code) pair for fixed-width BAQ
    (baq_mode in {3, 4, 5}, total SCode width = baq_mode bits)."""
    sign = reader.read_bit()
    mcode = reader.read_uint(baq_mode - 1)
    return sign, mcode
