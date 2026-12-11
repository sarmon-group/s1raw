"""Small runnable example of the Group B user-data decoding engine.

Shows the three stages of turning a Sentinel-1 packet's compressed User
Data Field into complex I/Q samples:

  1. Huffman decoding of FDBAQ magnitude codes   (s1raw.decode.huffman)
  2. BAQ/FDBAQ sample reconstruction             (s1raw.decode.reconstruction)
  3. Full User Data Field decode, all 4 channels (s1raw.decode.user_data)

Stage 3 is demonstrated on a small *synthetic* Format C (5-bit BAQ) packet
built byte-by-byte in this script, so no external data file is needed.

Usage:
    python examples/usr_data_decode.py

Run it from a checkout that contains the full s1raw package with the
decode engine (e.g. the "sentinel-1-decorder COMPLETE CODE" folder or
midsteps/step6); the script also auto-locates such a folder next to it.
"""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path


def _bootstrap_s1raw() -> None:
    """Make `s1raw` (with the decode engine) importable.

    Tries a plain import first; otherwise scans the sibling folders of this
    project for one containing both s1raw/bitstream.py and
    s1raw/decode/user_data.py and prepends it to sys.path.
    """
    try:
        import s1raw.decode.user_data  # noqa: F401
        return
    except ImportError:
        pass
    project = Path(__file__).resolve().parents[2]
    candidates = [project / "sentinel-1-decorder COMPLETE CODE", project / "midsteps" / "step6"]
    env_root = os.environ.get("S1RAW_ROOT")
    if env_root:
        candidates.insert(0, Path(env_root))
    for cand in candidates:
        if (cand / "s1raw" / "bitstream.py").is_file() and (cand / "s1raw" / "decode" / "user_data.py").is_file():
            sys.path.insert(0, str(cand))
            return
    raise ImportError(
        "could not locate an s1raw package with the decode engine; "
        "run from the COMPLETE CODE folder or set S1RAW_ROOT"
    )


_bootstrap_s1raw()

import numpy as np

from s1raw.bitstream import BitReader
from s1raw.decode.huffman import decode_mcode, decode_scode
from s1raw.decode.reconstruction import reconstruct_baq, reconstruct_fdbaq
from s1raw.decode.user_data import BLOCK_SIZE, decode_user_data
from s1raw.packet.secondary_header import SecondaryHeader


class BitWriter:
    """Minimal MSB-first bit writer used to synthesise a test packet."""

    def __init__(self) -> None:
        self._bits: list[int] = []

    def write_uint(self, value: int, length: int) -> None:
        for i in range(length - 1, -1, -1):
            self._bits.append((value >> i) & 1)

    def align(self, boundary_bits: int = 16) -> None:
        while len(self._bits) % boundary_bits:
            self._bits.append(0)

    def to_bytes(self) -> bytes:
        self.align(8)
        return bytes(
            int("".join(map(str, self._bits[i : i + 8])), 2) for i in range(0, len(self._bits), 8)
        )


def make_header(baq_mode: int, test_mode: int, nq: int) -> SecondaryHeader:
    """Build a SecondaryHeader with dummy fields but the ones that matter."""
    values = {}
    for f in dataclasses.fields(SecondaryHeader):
        is_bool = f.type in (bool, "bool")
        values[f.name] = False if is_bool else 0
    values.update(baq_mode=baq_mode, test_mode=test_mode, number_of_quads=nq)
    return SecondaryHeader(**values)


def encode_channel_baq(samples: list[tuple[int, int]], baq_mode: int, thidx: int | None) -> bytes:
    """Encode one BAQ channel section (one block, THIDX prefix if given)."""
    w = BitWriter()
    if thidx is not None:
        w.write_uint(thidx, 8)
    for sign, mcode in samples:
        w.write_uint(sign, 1)
        w.write_uint(mcode, baq_mode - 1)
    w.align(16)
    return w.to_bytes()


def demo_huffman() -> None:
    print("== 1. Huffman decoding of FDBAQ magnitude codes ==")
    for codeword, brc in [("0", 0), ("110", 0), ("111111", 2), ("11111100", 4), ("111111111", 4)]:
        k = {0: 4, 2: 7, 4: 16}[brc]
        padded = codeword.ljust((len(codeword) + 7) // 8 * 8, "0")
        reader = BitReader(int(padded, 2).to_bytes(len(padded) // 8, "big"))
        print(f"   codeword {codeword:>9} (BRC={brc}, k={k:>2}) -> mcode {decode_mcode(reader, k)}")
    reader = BitReader(bytes([0b1_0100_000]))  # sign=1, then "010..." -> mcode 1 at BRC=4
    print(f"   SCode sign+magnitude (BRC=4): {decode_scode(reader, 4)}")
    print()


def demo_reconstruction() -> None:
    print("== 2. BAQ / FDBAQ sample reconstruction ==")
    print(f"   BAQ5  sign=1 mcode=11 thidx=9   -> {reconstruct_baq(1, 11, 5, 9):.4f}  (spec 4.3 ex.2)")
    print(f"   BAQ5  sign=0 mcode=15 thidx=9   -> {reconstruct_baq(0, 15, 5, 9):.4f}  (spec 4.3 ex.3)")
    print(f"   FDBAQ sign=0 mcode=5  brc=2 thidx=239 -> {reconstruct_fdbaq(0, 5, 2, 239):.4f}  (NRL*SF)")
    print()


def demo_full_decode() -> None:
    print("== 3. Full User Data Field decode (synthetic Format C, 5-bit BAQ) ==")
    nq = 8  # quads -> 16 complex samples; one BAQ block per channel (< BLOCK_SIZE)
    baq_mode, thidx = 5, 9
    ie = [(0, 3), (1, 5), (0, 15), (0, 0), (1, 1), (0, 7), (1, 2), (0, 11)]
    io = [(1, 0), (0, 4), (1, 9), (0, 2), (0, 6), (1, 8), (0, 1), (1, 13)]
    qe = [(0, 2), (0, 10), (1, 3), (0, 14), (1, 6), (0, 5), (1, 12), (0, 8)]
    qo = [(1, 7), (0, 0), (0, 9), (1, 4), (0, 12), (1, 1), (0, 15), (1, 5)]

    user_data = (
        encode_channel_baq(ie, baq_mode, None)
        + encode_channel_baq(io, baq_mode, None)
        + encode_channel_baq(qe, baq_mode, thidx)  # THIDX travels in the QE channel
        + encode_channel_baq(qo, baq_mode, None)
    )
    header = make_header(baq_mode=baq_mode, test_mode=0, nq=nq)
    print(f"   format type: {header.format_type()}   NQ={nq}  user data={len(user_data)} bytes")

    iq = decode_user_data(header, user_data)
    print(f"   decoded {iq.shape[0]} complex64 samples:")
    for j in range(nq):
        print(f"     sample {2*j:>2}: {iq[2*j].real:+8.4f} {iq[2*j].imag:+8.4f}i    sample {2*j+1:>2}: {iq[2*j+1].real:+8.4f} {iq[2*j+1].imag:+8.4f}i")

    # spot-check: sample 0 = IE(0) + i*QE(0) = reconstruct_baq(0,3,5,9) + i*reconstruct_baq(0,2,5,9)
    expect = reconstruct_baq(0, 3, baq_mode, thidx) + 1j * reconstruct_baq(0, 2, baq_mode, thidx)
    assert np.isclose(iq[0], expect), (iq[0], expect)
    print(f"   spot-check sample 0 == {expect:.4f}  OK")
    print()
    print(f"BLOCK_SIZE used for BAQ blocks: {BLOCK_SIZE} samples")


if __name__ == "__main__":
    demo_huffman()
    demo_reconstruction()
    demo_full_decode()
