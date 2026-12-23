# Sentinel1Decoder By SARMON

[![Test](https://github.com/sarmon-group/s1raw/actions/workflows/test.yml/badge.svg)](https://github.com/sarmon-group/s1raw/actions/workflows/test.yml)
[![Publish](https://github.com/sarmon-group/s1raw/actions/workflows/publish.yml/badge.svg)](https://github.com/sarmon-group/s1raw/actions/workflows/publish.yml)
[![PyPI](https://img.shields.io/pypi/v/s1raw)](https://pypi.org/project/s1raw/)

Python library to decode and focus sentinel 1 level 0 raw imagery


## Goal

This library has the goal to make the Sentinel-1 raw dataset available to everyone.
It gives researchers a Python interface to the algorithms, in code that is easy to read.
We want to help people use Sentinel-1 data and explore it further.
This is important because the SLC product filters out some of the information in the raw data.


## Setup

Requirement: Python 3.10 or later.

### 1. Create a virtual environment

```bash
python -m venv env
```

Activate it.
- Windows: `env\Scripts\activate`
- macOS/Linux: `source env/bin/activate`

### 2. Install the package

Install the package from PyPI. This also installs `numpy` and `pandas`.

```bash
pip install s1raw
```

### Install from source

Do this only if you want to change the code. Clone the repository, then install it in editable mode.

```bash
git clone https://github.com/sarmon-group/s1raw.git
cd s1raw
pip install -e ".[dev]"
```

The `dev` extra adds `pytest`. Run the tests with this command.

```bash
python -m pytest tests
```

## Command-line usage

After you install the package, run the CLI from any folder with `python -m s1raw`.

```bash
python -m s1raw --help
```

The CLI has 3 commands.

### `inspect`

Print a summary of one RAW .SAFE product: packet counts and format types for each polarisation.

```bash
python -m s1raw inspect path/to/product.SAFE
```

### `export-metadata`

Decode packet headers only, not sample data, to a CSV or Parquet file.

```bash
python -m s1raw export-metadata path/to/product.SAFE hh -o metadata.csv
```

Use a `.parquet` output path to write Parquet instead of CSV.

### `export-iq`

Decode echo samples to a `.npy` complex64 matrix, one row for each packet.
The command decodes all 4 data formats: Bypass, Decimation Only, BAQ and FDBAQ.

Caution: the command drops each packet that it cannot decode. The matrix can then have fewer rows than the product has echo packets.

```bash
python -m s1raw export-iq path/to/product.SAFE hh -o iq.npy
```

Add `--signal-type` to select a different signal type. The default, `0`, is Echo.

#### Number of workers

`export-iq` decodes the packets in parallel processes. By default, it uses one process for each CPU core.
Use `--max-workers` to set the number of processes. A smaller number uses less CPU and memory.

```bash
python -m s1raw export-iq path/to/product.SAFE hh -o iq.npy --max-workers 4
```

In Python, use the `max_workers` argument. Keep the `if __name__ == "__main__":` line.
Without it, the worker processes fail to start on Windows and macOS.

```python
from s1raw.product import S1RawProduct

if __name__ == "__main__":
    product = S1RawProduct("path/to/product.SAFE")
    matrix, meta = product.decode_echo_matrix("hh", max_workers=4)
```