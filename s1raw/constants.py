# ============================================================================
# Sentinel-1 Level-0 user data decoding -- lookup tables (Group B: engine data)
# ----------------------------------------------------------------------------
# Sentinel-1 downlinks raw SAR echoes as CCSDS space packets whose User Data
# Field carries *compressed* complex I/Q samples.  Depending on the BAQ mode
# flag in the secondary header, samples are either:
#   * Bypass / decimation-only (format A/B): raw 10-bit signed-magnitude codes,
#   * BAQ  (format C):  fixed 3/4/5-bit codes, grouped in 128-sample blocks,
#   * FDBAQ(format D):  Huffman-coded codes whose bit rate code (BRC 0-4) is
#     sent once per block.
# Turning those compressed codes back into sample values needs the normative
# reconstruction tables of ESA's "Sentinel-1 SAR Space Packet Protocol Data
# Unit" specification (S1-IF-ASD-PL-0007, issue 13): the simple reconstruction
# parameters A/B (Table 5.2-1), the normalised reconstruction levels NRL
# (Table 5.2-2), the sigma factors SF (Table 5.2-3), the per-BRC number of
# quantisation levels k, and the header code tables used to interpret the
# secondary header fields.  This module holds exactly those tables -- it is
# data, not logic; every entry cites its source table so it can be spot-checked
# against ESA-DOCS/S1-IF-ASD-PL-0007 ... .pdf directly.
# ============================================================================
from __future__ import annotations

import numpy as np

# Reference sampling frequency used by the secondary header's
# engineering-value formulas (spec section 3.2.5), in MHz.
F_REF_MHZ = 37.53472224

# --- Table 3.2-4: Earth Coverage Configuration (ECC) number -> acquisition mode
ECC_MODE = {
    0: "contingency", 1: "Stripmap 1", 2: "Stripmap 2", 3: "Stripmap 3",
    4: "Stripmap 4", 5: "Stripmap 5-N", 6: "Stripmap 6", 7: "contingency",
    8: "Interferometric Wide Swath", 9: "Wave Mode", 10: "Stripmap 5-S",
    11: "Stripmap 1 w/o interl.Cal", 12: "Stripmap 2 w/o interl.Cal",
    13: "Stripmap 3 w/o interl.Cal", 14: "Stripmap 4 w/o interl.Cal",
    15: "RFC mode", 16: "Test Mode", 17: "Elevation Notch S3",
    18: "Azimuth Notch S1", 19: "Azimuth Notch S2", 20: "Azimuth Notch S3",
    21: "Azimuth Notch S4", 22: "Azimuth Notch S5-N", 23: "Azimuth Notch S5-S",
    24: "Azimuth Notch S6", 25: "Stripmap 5-N w/o interl.Cal",
    26: "Stripmap 5-S w/o interl.Cal", 27: "Stripmap 6 w/o interl.Cal",
    28: "contingency", 29: "contingency", 30: "contingency",
    31: "Elevation Notch S3 w/o interl.Cal", 32: "Extra Wide Swath",
    33: "Azimuth Notch S1 w/o interl.Cal", 34: "Azimuth Notch S3 w/o interl.Cal",
    35: "Azimuth Notch S6 w/o interl.Cal", 36: "contingency",
    37: "Noise Characterisation S1", 38: "Noise Characterisation S2",
    39: "Noise Characterisation S3", 40: "Noise Characterisation S4",
    41: "Noise Characterisation S5-N", 42: "Noise Characterisation S5-S",
    43: "Noise Characterisation S6", 44: "Noise Characterisation EWS",
    45: "Noise Characterisation IWS", 46: "Noise Characterisation Wave",
    47: "contingency",
}

# --- Tables 3.2-15 / 3.2-17: polarisation (POL) code -> Tx/Rx polarisation
POLARISATION = {
    0: "Tx H only", 1: "Tx H / Rx H (co-pol)", 2: "Tx H / Rx V (cross-pol)",
    3: "Tx H / Rx V+H", 4: "Tx V only", 5: "Tx V / Rx H (cross-pol)",
    6: "Tx V / Rx V (co-pol)", 7: "Tx V / Rx V+H",
}

# --- Tables 3.2-18 / 3.2.5.14.3: signal type (SIGTYP) code -> packet content
SIGNAL_TYPE = {
    0: "Echo", 1: "Noise", 8: "Tx Cal", 9: "Rx Cal", 10: "EPDN Cal",
    11: "TA Cal", 12: "APDN Cal", 15: "TxH Cal Iso",
}

# --- Tables 3.2-5.13.2.4 / 3.2.5.14.1: calibration type and calibration mode
CAL_TYPE = {
    0: "Tx Cal", 1: "Rx Cal", 2: "EPDN Cal", 3: "TA Cal", 4: "APDN Cal",
    7: "TxH Cal Iso",
}
CAL_MODE = {
    0: "Interleaved internal cal (PCC2)", 1: "Internal cal preamble/postamble (PCC2)",
    2: "Phase coded characterisation (PCC32)", 3: "Phase coded characterisation (RF672)",
}

# --- Table 3.2-2: BAQ mode (BAQMOD) code -> compression scheme name
BAQ_MODE_NAMES = {
    0: "Bypass", 3: "BAQ 3-bit", 4: "BAQ 4-bit", 5: "BAQ 5-bit",
    12: "FDBAQ Mode 0", 13: "FDBAQ Mode 1", 14: "FDBAQ Mode 2",
}

# User Data Field format type keyed by BAQ mode (Table 3.3-2).
# TSTMOD 0/4/6 => measurement-mode operation; 5/7 => test-mode-only Format A.
FORMAT_TYPE_BY_BAQ_MODE = {0: "B", 3: "C", 4: "C", 5: "C", 12: "D", 13: "D", 14: "D"}


def determine_format_type(baq_mode: int, test_mode: int) -> str:
    """Resolve the User Data Field format type for a packet.

    Inputs:
        baq_mode: BAQMOD field of the secondary header (0, 3, 4, 5, 12-14).
        test_mode: TSTMOD field of the secondary header; 5/7 with BAQ bypass
            select the test-only Format A.
    Output:
        Format type letter "A", "B", "C" or "D" per Table 3.3-2.
    """
    if baq_mode == 0 and test_mode in (5, 7):
        return "A"
    return FORMAT_TYPE_BY_BAQ_MODE[baq_mode]


# --- Table 3.2-5 (3.2.5.4): range decimation filter bank ---------------------
# RGDEC code -> (decimation ratio L, decimation ratio M, filter length N_F, swath)
RANGE_DECIMATION = {
    0: (3, 4, 28, "Full Bandwidth"),
    1: (2, 3, 28, "S1, WV1"),
    3: (5, 9, 32, "S2"),
    4: (4, 9, 40, "S3"),
    5: (3, 8, 48, "S4"),
    6: (1, 3, 52, "S5"),
    7: (1, 6, 92, "EW1"),
    8: (3, 7, 36, "IW1"),
    9: (5, 16, 68, "S6, IW3"),
    10: (3, 26, 120, "EW2, EW3, EW4, EW5"),
    11: (4, 11, 44, "IW2, WV2"),
}

# --- Table 5.2-1: simple reconstruction parameter values A and B -----------------
# Row index = THIDX (0..16). Columns: A3, A4, A5 (BAQ) and B0..B4 (FDBAQ/BRC).
_SIMPLE_RECON_COLUMNS = ("A3", "A4", "A5", "B0", "B1", "B2", "B3", "B4")
_nan = np.nan
_SIMPLE_RECON_ROWS = [
    # THIDX   A3      A4      A5       B0      B1      B2      B3       B4
    [3.0000, 7.0000, 15.0000, 3.0000, 4.0000, 6.0000, 9.0000, 15.0000],   # 0
    [3.0000, 7.0000, 15.0000, 3.0000, 4.0000, 6.0000, 9.0000, 15.0000],   # 1
    [3.1200, 7.0000, 15.0000, 3.1600, 4.0800, 6.0000, 9.0000, 15.0000],   # 2
    [3.5500, 7.1700, 15.0000, 3.5300, 4.3700, 6.1500, 9.0000, 15.0000],   # 3
    [_nan, 7.4000, 15.0000, _nan, _nan, 6.5000, 9.3600, 15.0000],         # 4
    [_nan, 7.7600, 15.0000, _nan, _nan, 6.8800, 9.5000, 15.0000],         # 5
    [_nan, _nan, 15.4400, _nan, _nan, _nan, 10.1000, 15.2200],           # 6
    [_nan, _nan, 15.5600, _nan, _nan, _nan, _nan, 15.5000],              # 7
    [_nan, _nan, 16.1100, _nan, _nan, _nan, _nan, 16.0500],              # 8
    [_nan, _nan, 16.3800, _nan, _nan, _nan, _nan, _nan],                 # 9
    [_nan, _nan, 16.6500, _nan, _nan, _nan, _nan, _nan],                 # 10
    [_nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan],                    # 11
    [_nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan],                    # 12
    [_nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan],                    # 13
    [_nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan],                    # 14
    [_nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan],                    # 15
    [_nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan],                    # 16
]
SIMPLE_RECON_TABLE = np.array(_SIMPLE_RECON_ROWS, dtype=np.float64)
SIMPLE_RECON_COLUMN_INDEX = {name: i for i, name in enumerate(_SIMPLE_RECON_COLUMNS)}

# --- Table 5.2-2: normalised reconstruction levels (NRL) ------------------------
# Row index = magnitude code (0..15). Columns: BAQ3, BAQ4, BAQ5, BRC0..BRC4.
#
# NOTE: the worked "Example" boxes in spec sections 4.3/4.4 use NRL values
# that do not match this table (e.g. MCode=5/BRC2 example uses NRL=2.5084,
# this table has 2.5369 for that cell) while their sigma factor and final
# arithmetic ARE internally self-consistent with the *stale* NRL value.
# This table (5.2-2) is the one actually cited by the decoding algorithm
# text ("the values NRL ... are to be addressed in the corresponding
# tables") and is used here; the prose examples appear to reference an
# older table revision that was never reconciled in the document.
_NRL_COLUMNS = ("BAQ3", "BAQ4", "BAQ5", "BRC0", "BRC1", "BRC2", "BRC3", "BRC4")
_NRL_ROWS = [
    # MCode   BAQ3    BAQ4    BAQ5     BRC0    BRC1    BRC2    BRC3     BRC4
    [0.2490, 0.1290, 0.0660, 0.3637, 0.3042, 0.2305, 0.1702, 0.1130],    # 0
    [0.7681, 0.3900, 0.1985, 1.0915, 0.9127, 0.6916, 0.5107, 0.3389],    # 1
    [1.3655, 0.6601, 0.3320, 1.8208, 1.5216, 1.1528, 0.8511, 0.5649],    # 2
    [2.1864, 0.9471, 0.4677, 2.6406, 2.1313, 1.6140, 1.1916, 0.7908],    # 3
    [_nan, 1.2623, 0.6061, _nan, 2.8426, 2.0754, 1.5321, 1.0167],        # 4
    [_nan, 1.6261, 0.7487, _nan, _nan, 2.5369, 1.8726, 1.2428],          # 5
    [_nan, 2.0793, 0.8964, _nan, _nan, 3.1191, 2.2131, 1.4687],          # 6
    [_nan, 2.7467, 1.0510, _nan, _nan, _nan, 2.5536, 1.6947],            # 7
    [_nan, _nan, 1.2143, _nan, _nan, _nan, 2.8942, 1.9206],              # 8
    [_nan, _nan, 1.3896, _nan, _nan, _nan, 3.3744, 2.1466],              # 9
    [_nan, _nan, 1.5800, _nan, _nan, _nan, _nan, 2.3725],                # 10
    [_nan, _nan, 1.7914, _nan, _nan, _nan, _nan, 2.5985],                # 11
    [_nan, _nan, 2.0329, _nan, _nan, _nan, _nan, 2.8244],                # 12
    [_nan, _nan, 2.3234, _nan, _nan, _nan, _nan, 3.0504],                # 13
    [_nan, _nan, 2.6971, _nan, _nan, _nan, _nan, 3.2764],                # 14
    [_nan, _nan, 3.2692, _nan, _nan, _nan, _nan, 3.6623],                # 15
]
NRL_TABLE = np.array(_NRL_ROWS, dtype=np.float64)
NRL_COLUMN_INDEX = {name: i for i, name in enumerate(_NRL_COLUMNS)}

# --- Table 5.2-3: sigma factors (SF), indexed by THIDX (0..255) ----------------
# NOTE: THIDX 153 and 154 are both printed as 130.66 in the source PDF
# (page 80) -- transcribed verbatim; flagged here in case this turns out to
# be a typesetting artifact rather than genuine data.
SF_TABLE = np.array([
    0.00, 0.63, 1.25, 1.88, 2.51, 3.13, 3.76, 4.39, 5.01, 5.64,
    6.27, 6.89, 7.52, 8.15, 8.77, 9.40, 10.03, 10.65, 11.28, 11.91,
    12.53, 13.16, 13.79, 14.41, 15.04, 15.67, 16.29, 16.92, 17.55, 18.17,
    18.80, 19.43, 20.05, 20.68, 21.31, 21.93, 22.56, 23.19, 23.81, 24.44,
    25.07, 25.69, 26.32, 26.95, 27.57, 28.20, 28.83, 29.45, 30.08, 30.71,
    31.33, 31.96, 32.59, 33.21, 33.84, 34.47, 35.09, 35.72, 36.35, 36.97,
    37.60, 38.23, 38.85, 39.48, 40.11, 40.73, 41.36, 41.99, 42.61, 43.24,
    43.87, 44.49, 45.12, 45.75, 46.37, 47.00, 47.63, 48.25, 48.88, 49.51,
    50.13, 50.76, 51.39, 52.01, 52.64, 53.27, 53.89, 54.52, 55.15, 55.77,
    56.40, 57.03, 57.65, 58.28, 58.91, 59.53, 60.16, 60.79, 61.41, 62.04,
    62.98, 64.24, 65.49, 66.74, 68.00, 69.25, 70.50, 71.76, 73.01, 74.26,
    75.52, 76.77, 78.02, 79.28, 80.53, 81.78, 83.04, 84.29, 85.54, 86.80,
    88.05, 89.30, 90.56, 91.81, 93.06, 94.32, 95.57, 96.82, 98.08, 99.33,
    100.58, 101.84, 103.09, 104.34, 105.60, 106.85, 108.10, 109.35, 110.61, 111.86,
    113.11, 114.37, 115.62, 116.87, 118.13, 119.38, 120.63, 121.89, 123.14, 124.39,
    125.65, 126.90, 128.15, 130.66, 130.66, 131.91, 133.17, 134.42, 135.67, 136.93,
    138.18, 139.43, 140.69, 141.94, 143.19, 144.45, 145.70, 146.95, 148.21, 149.46,
    150.71, 151.97, 153.22, 154.47, 155.73, 156.98, 158.23, 159.49, 160.74, 161.99,
    163.25, 164.50, 165.75, 167.01, 168.26, 169.51, 170.77, 172.02, 173.27, 174.53,
    175.78, 177.03, 178.29, 179.54, 180.79, 182.05, 183.30, 184.55, 185.81, 187.06,
    188.31, 189.57, 190.82, 192.07, 193.33, 194.58, 195.83, 197.09, 198.34, 199.59,
    200.85, 202.10, 203.35, 204.61, 205.86, 207.11, 208.37, 209.62, 210.87, 212.13,
    213.38, 214.63, 215.89, 217.14, 218.39, 219.65, 220.90, 222.15, 223.41, 224.66,
    225.91, 227.17, 228.42, 229.67, 230.93, 232.18, 233.43, 234.69, 235.94, 237.19,
    238.45, 239.70, 240.95, 242.21, 243.46, 244.71, 245.97, 247.22, 248.47, 249.73,
    250.98, 252.23, 253.49, 254.74, 255.99, 255.99,
], dtype=np.float64)
assert SF_TABLE.shape == (256,)

# --- BAQ / FDBAQ Huffman bit-rate-code -> number of quantisation levels k ----
# (Fig. 4-7 .. Fig. 4-11); magnitude codes range 0..k-1.
K_BY_BRC = {0: 4, 1: 5, 2: 7, 3: 10, 4: 16}

# (simple_reconstruction_threshold, max_mcode) per BAQ mode / BRC, from the
# piecewise S_Value definitions in sections 4.3 and 4.4.
BAQ_RECON_PARAMS = {
    3: (3, 3, "BAQ3", "A3"),
    4: (5, 7, "BAQ4", "A4"),
    5: (10, 15, "BAQ5", "A5"),
}
FDBAQ_RECON_PARAMS = {
    0: (3, 3, "BRC0", "B0"),
    1: (3, 4, "BRC1", "B1"),
    2: (5, 6, "BRC2", "B2"),
    3: (6, 9, "BRC3", "B3"),
    4: (8, 15, "BRC4", "B4"),
}
