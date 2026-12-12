"""Decodes a Space Packet's User Data Field into a complex I/Q sample array.

Formats A ("Bypass") and B ("Decimation Only") are done: fixed 10-bit
SCodes, no blocks, no compression. The four channel sections IE, IO, QE,
QO are each padded to a 16-bit word boundary (Table 3.3-4), and the final
complex samples are interleaved as:

    complex(2*j - 1) = IE(j) + i * QE(j)
    complex(2*j)     = IO(j) + i * QO(j)      for j = 1..NQ

Formats C (BAQ) and D (FDBAQ) still need their block decoders.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from s1raw.bitstream import BitReader
from s1raw.packet.secondary_header import SecondaryHeader

Decoder = Callable[["BitReader", Optional[int], Optional[int]], tuple[int, int]]


def _decode_blocked_channel(
    reader: BitReader,
    nq: int,
    block_size: int,
    prefix_bits: int,
    decoder: Decoder,
    external_per_block: Optional[list[int]] = None,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Decode one channel section: `nq` (sign, mcode) SCodes grouped into
    blocks of `block_size`, each optionally preceded by an inline prefix.
    Aligns to the next 16-bit word boundary once finished."""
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


def _samples_to_plain_values(samples: list[tuple[int, int]]) -> np.ndarray:
    return np.array([-m if s else m for s, m in samples], dtype=np.float64)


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

    raise NotImplementedError(f"format type {fmt!r} not implemented yet")
