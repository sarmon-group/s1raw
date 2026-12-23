"""High-level entry point: a RAW .SAFE product, decoded on demand."""
from __future__ import annotations

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from s1raw.decode.user_data import UserDataDecodeError, decode_user_data
from s1raw.io.annot_file import read_annot_file
from s1raw.io.index_file import read_index_file
from s1raw.io.safe_product import SafeProduct
from s1raw.metadata import read_packet_metadata
from s1raw.packet.packet_reader import RawPacket, iter_packets, read_packet_at, read_packet_from


def _decode_chunk_into_memmap( # One worker job, 
    dat_path: str,
    offsets: list[int], # offsets are the packet offsets (byte poistion of each packet in the .dat for this group only)
    start_row: int, # the group first matrix row
    memmap_path: str, # the temp file that hold the matrix
    shape: tuple[int, int],
) -> list[bool]:
    # open the temp file as an array complex 64 is for the I +j Q (I is 32 adn Q is 32), r+ read and write
    matrix = np.memmap(memmap_path, dtype=np.complex64, mode="r+", shape=shape)
    kept = [] # binary list for each packet if the decoding succeeded
    with open(dat_path, "rb") as fh:
        for local_i, offset in enumerate(offsets):
            raw_packet = read_packet_from(fh, offset)
            try:
                row = decode_user_data(raw_packet.secondary, raw_packet.user_data)
            except UserDataDecodeError:
                kept.append(False)
                continue
            matrix[start_row + local_i, : row.shape[0]] = row
            kept.append(True)
    matrix.flush() # Enforce writing updates on the disk ( the memap is in the ram and disk...)
    return kept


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

    def decode_echo_matrix(
        self, polarisation: str, signal_type: int = 0, max_workers: Optional[int] = None
    ) -> tuple[np.ndarray, pd.DataFrame]:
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

        Packets are independent, so decoding is split across
        `max_workers` processes (default: one per CPU core).
        """
        meta = self.metadata(polarisation)
        selected = meta[meta["signal_type"] == signal_type]
        offsets = selected["offset"].to_numpy()

        max_len = int(selected["number_of_samples"].max()) if len(selected) else 0
        shape = (len(offsets), max_len)

        if len(offsets) == 0:
            return np.empty(shape, dtype=np.complex64), selected
        # Splitting the work into the workers
        dat_path = str(self._dat_path(polarisation))
        n_workers = max_workers or os.cpu_count() or 1
        n_chunks = max(1, min(n_workers * 2, len(offsets)))
        index_chunks = [idx for idx in np.array_split(np.arange(len(offsets)), n_chunks) if len(idx)]

        kept_mask = np.zeros(len(offsets), dtype=bool) # 2d binary information of decoding succeeding information
        fd, memmap_path = tempfile.mkstemp(suffix=".s1raw-iq.tmp") # Creating the memmap
        os.close(fd)
        try:
            disk_matrix = np.memmap(memmap_path, dtype=np.complex64, mode="w+", shape=shape)
            disk_matrix[:] = np.nan
            disk_matrix.flush()
            del disk_matrix  # release this process's mapping before workers open the file

            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                tasks = [
                    (
                        pool.submit(
                            _decode_chunk_into_memmap,
                            dat_path,
                            offsets[idx].tolist(),
                            int(idx[0]),
                            memmap_path,
                            shape,
                        ),
                        idx,
                    )
                    for idx in index_chunks
                ]
                for future, idx in tasks:
                    kept_mask[idx] = future.result() # Fill the mask

            # own copy, then release the mapping so the temp file can be removed
            disk_matrix = np.memmap(memmap_path, dtype=np.complex64, mode="r", shape=shape)
            matrix = np.array(disk_matrix)
            del disk_matrix
        finally:
            os.remove(memmap_path)

        return matrix[kept_mask], selected[kept_mask]
