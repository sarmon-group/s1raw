"""High-level entry point: a RAW .SAFE product, decoded on demand."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from s1raw.decode.user_data import UserDataDecodeError, decode_user_data
from s1raw.io.annot_file import read_annot_file
from s1raw.io.index_file import read_index_file
from s1raw.io.safe_product import SafeProduct
from s1raw.metadata import read_packet_metadata
from s1raw.packet.packet_reader import RawPacket, iter_packets, read_packet_at


class S1RawProduct:
    """A Sentinel-1 Level-0 RAW .SAFE product directory."""

    def __init__(self, safe_dir: str | Path):
        self._safe = SafeProduct(safe_dir)
        self._metadata_cache: dict[str, pd.DataFrame] = {}

    @property
    def polarisations(self) -> list[str]:
        return self._safe.polarisations

    def _dat_path(self, polarisation: str) -> Path:
        return self._safe.measurement(polarisation).dat_path

    def metadata(self, polarisation: str) -> pd.DataFrame:
        if polarisation not in self._metadata_cache:
            self._metadata_cache[polarisation] = read_packet_metadata(self._dat_path(polarisation))
        return self._metadata_cache[polarisation]

    def index(self, polarisation: str) -> pd.DataFrame:
        """ESA-provided reference metadata from `*-index.dat`."""
        return read_index_file(self._safe.measurement(polarisation).index_path)

    def annotation(self, polarisation: str) -> pd.DataFrame:
        """ESA-provided reference metadata from `*-annot.dat`."""
        return read_annot_file(self._safe.measurement(polarisation).annot_path)

    def iter_raw_packets(self, polarisation: str):
        """Full decode pass: yields RawPacket (header + undecoded user data bytes)."""
        yield from iter_packets(self._dat_path(polarisation))

    def decode_packet(self, polarisation: str, raw_packet: RawPacket) -> np.ndarray:
        """Decode one packet's User Data Field into a complex64 I/Q array."""
        return decode_user_data(raw_packet.secondary, raw_packet.user_data)

    def decode_packet_at_offset(self, polarisation: str, offset: int) -> np.ndarray:
        raw_packet = read_packet_at(self._dat_path(polarisation), offset)
        return decode_user_data(raw_packet.secondary, raw_packet.user_data)

    def decode_echo_matrix(self, polarisation: str, signal_type: int = 0) -> tuple[np.ndarray, pd.DataFrame]:
        """Decode every packet of a given signal type (0 = Echo, by
        default) into a 2D complex64 matrix, one row per packet, padded
        with NaN to the longest packet's sample count. Returns the matrix
        together with the metadata rows it was actually built from (rows
        that failed to decode -- a non-trivial fraction in some real
        products, see decode/user_data.py's UserDataDecodeError docstring
        -- are dropped and excluded from both).
        Everything a range/azimuth processor needs (PRI, SWST, Tx chirp
        parameters, sampling rate) travels with the matrix via this
        metadata frame.
        """
        meta = self.metadata(polarisation)
        selected = meta[meta["signal_type"] == signal_type]

        rows: list[np.ndarray] = []
        kept_mask: list[bool] = []
        for offset in selected["offset"].to_numpy():
            try:
                rows.append(self.decode_packet_at_offset(polarisation, int(offset)))
                kept_mask.append(True)
            except UserDataDecodeError:
                kept_mask.append(False)

        selected = selected[kept_mask]
        max_len = max((row.shape[0] for row in rows), default=0)
        matrix = np.full((len(rows), max_len), np.nan, dtype=np.complex64)
        for i, row in enumerate(rows):
            matrix[i, : row.shape[0]] = row

        return matrix, selected
