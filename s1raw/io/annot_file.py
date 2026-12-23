"""Decodes a RAW SAFE measurement's `*-annot.dat` side-car file.

Binary layout confirmed against support/s1-level-0-annot.xsd: fixed
26-byte, big-endian records (`annotRecordType`), repeated to EOF. The
schema declares CRCFlag/VCID.../channel... without the explicit bit-length
`sdf:block` used elsewhere, but the record totals to exactly 26 bytes only
if CRCFlag occupies a full byte and VCID*/channel* are packed into one
byte each (confirmed by byte-counting against the record length):

  offset 22: CRCFlag (1 byte, 0 or 1)
  offset 23: VCIDPresentFlag(bit0) | VCIDSpare(bit1) | VCID(bits2-7)
  offset 24: channel(bits0-1) | channelSpare(bits2-7)
  offset 25: spare (1 byte)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RECORD_LENGTH = 26

_DTYPE = np.dtype(
    [
        ("sensing_time_days", ">u2"),
        ("sensing_time_millisecs", ">u4"),
        ("sensing_time_microsecs", ">u2"),
        ("downlink_time_days", ">u2"),
        ("downlink_time_millisecs", ">u4"),
        ("downlink_time_microsecs", ">u2"),
        ("packet_length", ">u2"),
        ("frames", ">u2"),
        ("missing_frames", ">u2"),
        ("crc_flag", ">u1"),
        ("vcid_byte", ">u1"),
        ("channel_byte", ">u1"),
        ("spare", ">u1"),
    ]
)
assert _DTYPE.itemsize == RECORD_LENGTH

_MJD2000_EPOCH = pd.Timestamp("2000-01-01")


def _mjd2000_to_timestamp(days: np.ndarray, millisecs: np.ndarray, microsecs: np.ndarray) -> pd.DatetimeIndex:
    delta = (
        pd.to_timedelta(days, unit="D")
        + pd.to_timedelta(millisecs, unit="ms")
        + pd.to_timedelta(microsecs, unit="us")
    )
    return _MJD2000_EPOCH + delta


def read_annot_file(path: str | Path) -> pd.DataFrame:
    raw = np.fromfile(path, dtype=_DTYPE)

    vcid_byte = raw["vcid_byte"]
    channel_byte = raw["channel_byte"]

    df = pd.DataFrame(
        {
            "sensing_time": _mjd2000_to_timestamp(
                raw["sensing_time_days"], raw["sensing_time_millisecs"], raw["sensing_time_microsecs"]
            ),
            "downlink_time": _mjd2000_to_timestamp(
                raw["downlink_time_days"], raw["downlink_time_millisecs"], raw["downlink_time_microsecs"]
            ),
            "packet_length": raw["packet_length"].astype(np.uint16),
            "frames": raw["frames"].astype(np.uint16),
            "missing_frames": raw["missing_frames"].astype(np.uint16),
            "crc_flag": raw["crc_flag"].astype(bool),
            "vcid_present_flag": ((vcid_byte >> 7) & 0b1).astype(bool),
            "vcid": vcid_byte & 0b0011_1111,
            "channel": (channel_byte >> 6) & 0b11,
        }
    )
    df.index.name = "record"
    return df
