import numpy as np
import pytest

from s1raw.bitstream import BitReader
from s1raw.decode.huffman import decode_mcode
from s1raw.decode.reconstruction import reconstruct_baq, reconstruct_fdbaq


def _decode(bits: str, k: int) -> int:
    padded = bits.ljust((len(bits) + 7) // 8 * 8, "0")  # MSB-first: pad on the right
    reader = BitReader(int(padded, 2).to_bytes(len(padded) // 8, "big"))
    return decode_mcode(reader, k)


@pytest.mark.parametrize(
    "k,codeword,expected_mcode",
    [
        # Fig. 4-7, BRC=0, k=4
        (4, "0", 0), (4, "10", 1), (4, "110", 2), (4, "111", 3),
        # Fig. 4-8, BRC=1, k=5
        (5, "0", 0), (5, "10", 1), (5, "110", 2), (5, "1110", 3), (5, "1111", 4),
        # Fig. 4-9, BRC=2, k=7
        (7, "111110", 5), (7, "111111", 6),
        # Fig. 4-11, BRC=4, k=16 -- NOT a comma code, see huffman.py docstring
        (16, "00", 0), (16, "010", 1), (16, "011", 2),
        (16, "100", 3), (16, "101", 4),
        (16, "1100", 5), (16, "1101", 6), (16, "1110", 7),
        (16, "11110", 8), (16, "111110", 9),
        (16, "11111100", 10), (16, "11111101", 11),
        (16, "111111100", 12), (16, "111111101", 13),
        (16, "111111110", 14), (16, "111111111", 15),
    ],
)
def test_huffman_comma_code_matches_decoding_trees(k, codeword, expected_mcode):
    assert _decode(codeword, k) == expected_mcode


def test_baq_simple_reconstruction_example_4_3_2():
    # spec section 4.3, Example 2: 5-bit BAQ, THIDX=9, SCode=27 (11011 bin)
    # -> sign=1, MCode=11, SValue=-11 (simple reconstruction, no table lookup).
    assert reconstruct_baq(sign=1, mcode=11, baq_mode=5, thidx=9) == -11.0


def test_baq_simple_reconstruction_example_4_3_3():
    # Example 3: THIDX=9, SCode=15 (01111 bin) -> sign=0, MCode=15 (max) ->
    # uses A5_THIDX=9 = 16.3800 from Table 5.2-1.
    assert reconstruct_baq(sign=0, mcode=15, baq_mode=5, thidx=9) == pytest.approx(16.3800)


def test_fdbaq_normal_reconstruction_uses_current_table():
    # Not a byte-for-byte match of the spec's own worked Example 1 (whose
    # NRL=2.5084 is stale -- see constants.py note); this instead locks in
    # the value our Table 5.2-2 + 5.2-3 actually produce.
    value = reconstruct_fdbaq(sign=0, mcode=5, brc=2, thidx=239)
    assert value == pytest.approx(2.5369 * 237.19)
