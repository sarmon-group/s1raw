"""Builds a per-packet metadata table straight from the Space Packet
headers (fast pass: user data is skipped over, never decoded)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from s1raw.packet.packet_reader import iter_packet_headers


def read_packet_metadata(path: str | Path) -> pd.DataFrame:
    rows = []
    for ph in iter_packet_headers(path):
        p, s = ph.primary, ph.secondary
        rows.append(
            {
                "index": ph.index,                                        # 0-based packet position in the .dat file
                "offset": ph.offset,                                       # byte offset of this packet's primary header
                "packet_sequence_count": p.packet_sequence_count,          # mod-16384 counter, primary header
                "packet_data_field_length": p.packet_data_field_length,    # bytes in secondary header + user data
                "coarse_time_s": s.coarse_time_s,                          # datation: whole seconds (GPS time base)
                "fine_time_s": s.fine_time_s,                              # datation: sub-second fraction
                "data_take_id": s.data_take_id,                            # ground-assigned ID for the whole data take
                "ecc_number": s.ecc_number,                                # Elementary Configuration Code -> measurement mode (constants.ECC_MODE)
                "test_mode": s.test_mode,                                  # 0 = normal measurement, nonzero = instrument test mode
                "rx_channel_id": s.rx_channel_id,                          # 0 = RxV-pol channel, 1 = RxH-pol channel
                "instrument_configuration_id": s.instrument_configuration_id,  # onboard radar database / beam-table version in use
                "space_packet_count": s.space_packet_count,               # running count of packets since data-take start
                "pri_count": s.pri_count,                                  # running count of PRIs since ECC program start (can show gaps)
                "error_flag": s.error_flag,                                # True = parity error in the SES SSB message (packet should be discarded)
                "baq_mode": s.baq_mode,                                    # compression scheme: 0 Bypass, 3/4/5 BAQ n-bit, 12/13/14 FDBAQ 0/1/2
                "format_type": s.format_type(),                            # derived User Data Field layout: 'A'/'B'/'C'/'D'
                "baq_block_length": s.baq_block_length,                    # complex samples per BAQ block (always 256 operationally)
                "range_decimation_code": s.range_decimation_code,          # selects the decimation filter -> constants.RANGE_DECIMATION
                "sampling_frequency_mhz": s.sampling_frequency_mhz,        # range sampling rate after decimation, derived from the code above
                "rx_gain_db": s.rx_gain_db,                                # commanded receiver attenuation
                "tx_ramp_rate_mhz_per_us": s.tx_ramp_rate_mhz_per_us,      # transmitted chirp's linear-FM rate
                "tx_pulse_start_freq_mhz": s.tx_pulse_start_freq_mhz,      # transmitted chirp's start frequency
                "tx_pulse_length_us": s.tx_pulse_length_us,                # transmitted pulse duration
                "rank": s.rank,                                            # number of PRIs between Tx pulse and this echo's reception
                "pri_us": s.pri_us,                                        # Pulse Repetition Interval (time between Tx pulses)
                "swst_us": s.swst_us,                                      # Sampling Window Start Time within the PRI
                "swl_us": s.swl_us,                                        # Sampling Window Length (echo window duration)
                "ssb_flag": s.ssb_flag,                                    # SAS SSB field meaning: 0 = imaging/noise, 1 = calibration
                "polarisation_code": s.polarisation_code,                  # Tx/Rx polarisation combination -> constants.POLARISATION
                "signal_type": s.signal_type_code,                         # 0 Echo, 1 Noise, >=8 various Calibration types -> constants.SIGNAL_TYPE
                "swap_flag": s.swap_flag,                                  # toggles when dynamic swath parameters (e.g. SWST/SWL) are updated
                "swath_number": s.swath_number,                            # swath/beam in use for this PRI (0-127)
                "number_of_quads": s.number_of_quads,                      # NQ: samples per channel in the User Data Field
                "number_of_samples": s.number_of_samples,                  # total complex I/Q samples this packet decodes to (2*NQ)
                "user_data_length": ph.user_data_length,                   # bytes in the User Data Field (payload, excluding both headers)
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("index")
    return df
