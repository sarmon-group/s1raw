# Sentinel1Decoder By SARMON
Python library to decode and focus sentinel 1 level 0 raw imagery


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

Install the package in editable mode. This reads `pyproject.toml` and installs `numpy` and `pandas`.

```bash
pip install -e .
```

To run the tests, install the `dev` extra too. It adds `pytest`.

```bash
pip install -e ".[dev]"
```

## Command-line usage

Run the CLI from the repository root with `python -m s1raw`.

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

Caution: this command only decodes BAQ mode "Bypass" and "Decimation Only" data today. Most real Sentinel-1 echo data uses BAQ or FDBAQ compression instead. The command can fail with `NotImplementedError` on real products.

Decode echo samples to a `.npy` complex64 matrix.

```bash
python -m s1raw export-iq path/to/product.SAFE hh -o iq.npy
```

Add `--signal-type` to select a different signal type. The default, `0`, is Echo.