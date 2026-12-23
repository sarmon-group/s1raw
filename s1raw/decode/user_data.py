"""Decodes a Space Packet's User Data Field into a complex I/Q sample array.

Covers all four format types (spec section 4):
  A "Bypass"           -- fixed 10-bit SCodes, no blocks, no compression
  B "Decimation Only"  -- same as A, data already decimated
  C "Decimation+BAQ"   -- fixed (3/4/5)-bit SCodes in 128-sample BAQ blocks,
                          THIDX transmitted once per block in the QE channel
  D "Decimation+FDBAQ" -- Huffman-coded SCodes in 128-sample BAQ blocks,
                          Bit Rate Code (BRC) transmitted once per block in
                          the IE channel, THIDX once per block in QE

In all four formats the User Data Field is laid out as four consecutive
channel sections -- IE, IO, QE, QO -- each padded to a 16-bit word
boundary (Table 3.3-4), and the final complex samples are interleaved as:

    complex(2*j - 1) = IE(j) + i * QE(j)
    complex(2*j)     = IO(j) + i * QO(j)      for j = 1..NQ
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from s1raw.bitstream import BitReader
from s1raw.constants import K_BY_BRC
from s1raw.decode.huffman import decode_baq_scode, decode_mcode
from s1raw.decode.reconstruction import reconstruct_baq, reconstruct_fdbaq
from s1raw.packet.secondary_header import SecondaryHeader

BLOCK_SIZE = 128  # SCodes per BAQ block (all of NB-1 blocks); last block is the remainder.

Decoder = Callable[["BitReader", Optional[int], Optional[int]], tuple[int, int]]


class UserDataDecodeError(ValueError):
    """Raised when a packet's User Data Field cannot be decoded -- e.g. an
    out-of-range Bit Rate Code (valid range 0-4) is read where a BAQ block
    header is expected. In one real 2014 S1A product this hit ~18% of
    FDBAQ packets, concentrated in specific range-bin regions, with no
    Error/CRC/missing-frame flag ever set -- see the "caveat seen in real
    downlinked data" section of docs/packet_format.md for the evidence
    that this reflects a genuine dataset/instrument characteristic rather
    than a decoder bug. Treat it as a corrupt/undecodable packet to be
    skipped, not a programming error."""


def _decode_blocked_channel(
    reader: BitReader,
    nq: int,
    block_size: int,
    prefix_bits: int,
    decoder: Decoder,
    external_per_block: Optional[list[int]] = None,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Decode one channel section: `nq` (sign, mcode) SCodes grouped into
    blocks of `block_size`, each optionally preceded by an inline prefix
    (THIDX or BRC) and/or using an externally-supplied per-block value
    (e.g. BRC decoded earlier from the IE channel). Aligns to the next
    16-bit word boundary once finished, per the channel-level (not
    per-block) alignment shown in Fig. 4-2 / Fig. 4-5."""
    nb = math.ceil(nq / block_size)
    prefixes: list[int] = []
    samples: list[tuple[int, int]] = []
    for b in range(nb):
        n_codes = block_size if b < nb - 1 else nq - block_size * (nb - 1)
        inline_prefix = reader.read_uint(prefix_bits) if prefix_bits else None
        if inline_prefix is not None:
            prefixes.append(inline_prefix)
        external_value = external_per_block[b] if external_per_block is not None else None
        for _ in range(n_codes):
            samples.append(decoder(reader, inline_prefix, external_value))
    reader.align(16)
    return prefixes, samples


def _plain_decoder(reader: BitReader, _prefix: Optional[int], _external: Optional[int]) -> tuple[int, int]:
    # Format A/B: fixed 10-bit SCode = 1 sign bit + 9-bit magnitude, used as-is.
    sign = reader.read_bit()
    mcode = reader.read_uint(9)
    return sign, mcode


def _make_baq_decoder(baq_mode: int) -> Decoder:
    def decoder(reader: BitReader, _prefix: Optional[int], _external: Optional[int]) -> tuple[int, int]:
        return decode_baq_scode(reader, baq_mode)

    return decoder


def _brc_to_k(brc: int) -> int:
    try:
        return K_BY_BRC[brc]
    except KeyError:
        raise UserDataDecodeError(
            f"invalid Bit Rate Code {brc!r} (valid range is 0-4) -- undecodable packet"
        ) from None


def _ie_fdbaq_decoder(reader: BitReader, brc: Optional[int], _external: Optional[int]) -> tuple[int, int]:
    assert brc is not None
    sign = reader.read_bit()
    mcode = decode_mcode(reader, _brc_to_k(brc))
    return sign, mcode


def _shared_brc_fdbaq_decoder(reader: BitReader, _prefix: Optional[int], brc: Optional[int]) -> tuple[int, int]:
    assert brc is not None
    sign = reader.read_bit()
    mcode = decode_mcode(reader, _brc_to_k(brc))
    return sign, mcode


def _block_index_for_sample(i: int) -> int:
    return i // BLOCK_SIZE


def _samples_to_plain_values(samples: list[tuple[int, int]]) -> np.ndarray:
    return np.array([-m if s else m for s, m in samples], dtype=np.float64)


def _samples_to_baq_values(samples: list[tuple[int, int]], baq_mode: int, thidx_per_block: list[int]) -> np.ndarray:
    return np.array(
        [
            reconstruct_baq(sign, mcode, baq_mode, thidx_per_block[_block_index_for_sample(i)])
            for i, (sign, mcode) in enumerate(samples)
        ],
        dtype=np.float64,
    )


def _samples_to_fdbaq_values(
    samples: list[tuple[int, int]], brc_per_block: list[int], thidx_per_block: list[int]
) -> np.ndarray:
    return np.array(
        [
            reconstruct_fdbaq(
                sign, mcode, brc_per_block[_block_index_for_sample(i)], thidx_per_block[_block_index_for_sample(i)]
            )
            for i, (sign, mcode) in enumerate(samples)
        ],
        dtype=np.float64,
    )


def _interleave(ie: np.ndarray, io: np.ndarray, qe: np.ndarray, qo: np.ndarray) -> np.ndarray:
    nq = ie.shape[0]
    complex_samples = np.empty(2 * nq, dtype=np.complex64)
    complex_samples[0::2] = ie + 1j * qe
    complex_samples[1::2] = io + 1j * qo
    return complex_samples


def decode_user_data(secondary_header: SecondaryHeader, user_data: bytes) -> np.ndarray:
    """Decode a packet's User Data Field into a complex64 array of
    `secondary_header.number_of_samples` (= 2 * NQ) I/Q samples."""
    nq = secondary_header.number_of_quads
    fmt = secondary_header.format_type()
    reader = BitReader(user_data)

    try:
        if fmt in ("A", "B"):
            _, ie_samples = _decode_blocked_channel(reader, nq, nq, 0, _plain_decoder)
            _, io_samples = _decode_blocked_channel(reader, nq, nq, 0, _plain_decoder)
            _, qe_samples = _decode_blocked_channel(reader, nq, nq, 0, _plain_decoder)
            _, qo_samples = _decode_blocked_channel(reader, nq, nq, 0, _plain_decoder)
            ie = _samples_to_plain_values(ie_samples)
            io = _samples_to_plain_values(io_samples)
            qe = _samples_to_plain_values(qe_samples)
            qo = _samples_to_plain_values(qo_samples)
            return _interleave(ie, io, qe, qo)

        if fmt == "C":
            baq_mode = secondary_header.baq_mode
            decoder = _make_baq_decoder(baq_mode)
            _, ie_samples = _decode_blocked_channel(reader, nq, BLOCK_SIZE, 0, decoder)
            _, io_samples = _decode_blocked_channel(reader, nq, BLOCK_SIZE, 0, decoder)
            thidx_per_block, qe_samples = _decode_blocked_channel(reader, nq, BLOCK_SIZE, 8, decoder)
            _, qo_samples = _decode_blocked_channel(reader, nq, BLOCK_SIZE, 0, decoder)
            ie = _samples_to_baq_values(ie_samples, baq_mode, thidx_per_block)
            io = _samples_to_baq_values(io_samples, baq_mode, thidx_per_block)
            qe = _samples_to_baq_values(qe_samples, baq_mode, thidx_per_block)
            qo = _samples_to_baq_values(qo_samples, baq_mode, thidx_per_block)
            return _interleave(ie, io, qe, qo)

        if fmt == "D":
            brc_per_block, ie_samples = _decode_blocked_channel(reader, nq, BLOCK_SIZE, 3, _ie_fdbaq_decoder)
            _, io_samples = _decode_blocked_channel(
                reader, nq, BLOCK_SIZE, 0, _shared_brc_fdbaq_decoder, external_per_block=brc_per_block
            )
            thidx_per_block, qe_samples = _decode_blocked_channel(
                reader, nq, BLOCK_SIZE, 8, _shared_brc_fdbaq_decoder, external_per_block=brc_per_block
            )
            _, qo_samples = _decode_blocked_channel(
                reader, nq, BLOCK_SIZE, 0, _shared_brc_fdbaq_decoder, external_per_block=brc_per_block
            )
            ie = _samples_to_fdbaq_values(ie_samples, brc_per_block, thidx_per_block)
            io = _samples_to_fdbaq_values(io_samples, brc_per_block, thidx_per_block)
            qe = _samples_to_fdbaq_values(qe_samples, brc_per_block, thidx_per_block)
            qo = _samples_to_fdbaq_values(qo_samples, brc_per_block, thidx_per_block)
            return _interleave(ie, io, qe, qo)
    except IndexError as exc:
        raise UserDataDecodeError(
            f"ran out of User Data Field bytes while decoding a format {fmt!r} packet "
            f"(NQ={nq}) -- undecodable packet"
        ) from exc

    raise ValueError(f"unknown user data format type {fmt!r}")
