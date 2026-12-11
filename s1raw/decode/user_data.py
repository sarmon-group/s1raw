"""Decodes a Space Packet's User Data Field into a complex I/Q array.

TODO: not implemented yet. Will cover format types A-D (spec section 4).
"""
from __future__ import annotations

import numpy as np

from s1raw.packet.secondary_header import SecondaryHeader


def decode_user_data(secondary_header: SecondaryHeader, user_data: bytes) -> np.ndarray:
    """Decode a packet's User Data Field into a complex64 I/Q sample array."""
    raise NotImplementedError
