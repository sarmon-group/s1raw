"""Decodes a RAW SAFE measurement's `*-index.dat` side-car file.

Binary layout confirmed against support/s1-level-0-index.xsd: fixed
36-byte, big-endian records, repeated to EOF (Table/complexType `block`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RECORD_LENGTH = 36

_DTYPE = np.dtype(
    [
        ("date_and_time", ">f8"),  # MJD1950 days
        ("delta_time", ">f8"),  # ms
        ("delta_size", ">u4"),  # bytes
        ("data_units_offset", ">u4"),
        ("byte_offset", ">u8"),
        ("variable_size_flag", ">u1"),
        ("spare", ">u1", (3,)),
    ]
)
assert _DTYPE.itemsize == RECORD_LENGTH

_MJD1950_EPOCH = pd.Timestamp("1950-01-01")


def read_index_file(path: str | Path) -> pd.DataFrame:
    raw = np.fromfile(path, dtype=_DTYPE)
    df = pd.DataFrame(
        {
            "date_and_time_mjd1950": raw["date_and_time"].astype(np.float64),
            "date_and_time": _MJD1950_EPOCH + pd.to_timedelta(raw["date_and_time"].astype(np.float64), unit="D"),
            "delta_time_ms": raw["delta_time"].astype(np.float64),
            "delta_size": raw["delta_size"].astype(np.uint32),
            "data_units_offset": raw["data_units_offset"].astype(np.uint32),
            "byte_offset": raw["byte_offset"].astype(np.uint64),
            "variable_size_flag": raw["variable_size_flag"].astype(bool),
        }
    )
    df.index.name = "record"
    return df
