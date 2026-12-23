"""Command-line entry point: `python -m s1raw <command> ...`."""
from __future__ import annotations

import argparse
import sys

import numpy as np

from s1raw.product import S1RawProduct


def _cmd_inspect(args: argparse.Namespace) -> None:
    product = S1RawProduct(args.safe_dir)
    for pol in product.polarisations: # For each polarization
        meta = product.metadata(pol) # Pull the metadat for each polirzation
        print(f"polarisation={pol} packets={len(meta)}") # Print the polarization
        if len(meta):
            print(meta[["format_type", "signal_type", "swath_number", "number_of_samples"]].describe(include="all")) # Print Meta


def _cmd_export_metadata(args: argparse.Namespace) -> None:
    product = S1RawProduct(args.safe_dir)
    meta = product.metadata(args.polarisation)
    if args.output.endswith(".parquet"): #Meta data to parquet
        meta.to_parquet(args.output)
    else:
        meta.to_csv(args.output) # To CSV
    print(f"wrote {len(meta)} rows to {args.output}")


def _cmd_export_iq(args: argparse.Namespace) -> None:
    product = S1RawProduct(args.safe_dir)
    matrix, meta = product.decode_echo_matrix(
        args.polarisation, signal_type=args.signal_type, max_workers=args.max_workers
    )
    np.save(args.output, matrix) # Export the IQ data to npy
    print(f"wrote {matrix.shape[0]}x{matrix.shape[1]} complex64 matrix to {args.output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m s1raw")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="summarise a RAW .SAFE product")
    p_inspect.add_argument("safe_dir")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_meta = sub.add_parser("export-metadata", help="decode packet headers to CSV/Parquet")
    p_meta.add_argument("safe_dir")
    p_meta.add_argument("polarisation")
    p_meta.add_argument("-o", "--output", required=True)
    p_meta.set_defaults(func=_cmd_export_metadata)

    p_iq = sub.add_parser("export-iq", help="decode echo samples to a .npy complex64 matrix")
    p_iq.add_argument("safe_dir")
    p_iq.add_argument("polarisation")
    p_iq.add_argument("-o", "--output", required=True)
    p_iq.add_argument("--signal-type", type=int, default=0)
    p_iq.add_argument("--max-workers", type=int, default=None, help="decode processes to use (default: one per CPU core)")
    p_iq.set_defaults(func=_cmd_export_iq)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
