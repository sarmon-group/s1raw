"""Packet reader: walks through a .dat file and hands out one packet at a time.

A Sentinel-1 Level 0 measurement file (*.dat) is just packets glued back to
back. There are no separators and no table of contents inside the file:

    | packet 0                  | packet 1                  | packet 2 ...
    | 6 | 62 | user data (var.) | 6 | 62 | user data (var.) | 6 | 62 | ...
      ^    ^
      |    secondary header (M4): radar settings
      primary header (M2): says how many bytes follow it

So the only way to find packet 1 is to read packet 0's primary header,
which tells us its length. The reader repeats this "read the label, then
jump to the next label" step until the file ends:

    next offset = offset + 6 + packet_data_field_length
                = offset + 6 + 62 + user_data_length

Three ways to read, for three different jobs:

    iter_packets         every packet, WITH its user data      (decoding samples)
    iter_packet_headers  every packet, user data SKIPPED       (fast metadata pass)
    read_packet_at       ONE packet at a known byte offset     (random access)

The file is read piece by piece, never loaded whole: one polarisation's
.dat file can be several hundred MB.

This module does no bit cutting at all: it only moves through the file and
calls PrimaryHeader.parse / SecondaryHeader.parse.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

from s1raw.packet.primary_header import PRIMARY_HEADER_LENGTH, PrimaryHeader
from s1raw.packet.secondary_header import SECONDARY_HEADER_LENGTH, SecondaryHeader

@dataclass(slots= True, frozen = True)
class RawPacket:
    index: int
    offset: int
    primary: PrimaryHeader
    secondary: SecondaryHeader
    user_data: bytes

@dataclass(slots = True, frozen = True)
class PacketHeaders:
    """Lightweight record produced by the headers-only pass: no user data
        bytes are read, only skipped over."""

    index: int
    offset: int
    primary: PrimaryHeader
    secondary: SecondaryHeader
    user_data_length: int


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    """Read exactly n bytes, or 0 bytes at a clean end of file."""
    data = fh.read(n)
    if len(data) != n and len(data) != 0:
        raise EOFError(f"expected {n} bytes, got {len(data)} (truncated file)")
    return data

def iter_packets(path: str | Path) -> Iterator[RawPacket]:
    """Full decode pass: yields every packet with its user data bytes.
    
    Input:  path to a measurement .dat file.
    Output: RawPacket objects, in file order.
    Raises: EOFError if the file ends in the middle of a packet
    """
    with open(path, "rb") as fh:
        index = 0
        while True:
            offset = fh.tell()

            #---Primary header (6 bytes)---
            primary_bytes = _read_exact(fh, PRIMARY_HEADER_LENGTH)
            if not primary_bytes: # b"" -> clean end of file, no more packets
                return
            primary = PrimaryHeader.parse(primary_bytes)

            #---Secondary header (62 bytes)---
            secondary_bytes = _read_exact(fh, SECONDARY_HEADER_LENGTH)
            secondary = SecondaryHeader.parse(secondary_bytes)

            #---User data (rest of the packet)---
            user_data_length = primary.packet_data_field_length - SECONDARY_HEADER_LENGTH
            user_data = _read_exact(fh, user_data_length)

            yield RawPacket(index, offset, primary, secondary, user_data)
            index +=1


def iter_packet_headers(path: str | Path) -> Iterator[PacketHeaders]:
    """Fast metadata pass: seeks over the user data field instead of
    reading it, so a full-file header pass runs in seconds, not minutes.
    
    Input:  path to a measurement .dat file.
    Output: PacketHeaders objects, in file order.
    """
    with open(path, "rb") as fh:
        index = 0
        while True:
            offset = fh.tell()

            primary_bytes = _read_exact(fh, PRIMARY_HEADER_LENGTH)
            if not primary_bytes:
                return
            primary = PrimaryHeader.parse(primary_bytes)

            secondary_bytes = _read_exact(fh, SECONDARY_HEADER_LENGTH)
            secondary = SecondaryHeader.parse(secondary_bytes)

            user_data_length = primary.packet_data_field_length - SECONDARY_HEADER_LENGTH
            # No bytes are copied into memory here, the position just moves.
            fh.seek(user_data_length, io.SEEK_CUR)

            yield PacketHeaders(index, offset, primary, secondary, user_data_length)
            index += 1

def read_packet_from(fh: BinaryIO, offset: int) -> RawPacket:  
    # making the logic outside of read_packet_at so that it can be used by more functions
    fh.seek(offset)
    primary = PrimaryHeader.parse(_read_exact(fh, PRIMARY_HEADER_LENGTH))
    secondary = SecondaryHeader.parse(_read_exact(fh, SECONDARY_HEADER_LENGTH))
    user_data_length = primary.packet_data_field_length - SECONDARY_HEADER_LENGTH
    user_data = _read_exact(fh, user_data_length)
    return RawPacket(-1, offset, primary, secondary, user_data)


def read_packet_at(path: str | Path, offset: int) -> RawPacket:
    """Decode a single packet starting at a known byte offset (as reported
    by `iter_packet_headers` or `index.dat`'s byteOffset field).

    Input:  path to the .dat file, and the byte offset of a primary header.
            The offset MUST point at the start of a packet: any other value
            makes the parsers read garbage.
    Output: one RawPacket (index = -1, since we don't know its position).
    Raises: EOFError if the packet is cut off by the end of the file.
    """
    with open(path, "rb") as fh:
        return read_packet_from(fh, offset)
