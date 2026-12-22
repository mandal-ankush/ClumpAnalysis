"""Command line: python -m clump_analysis -snapshot 0"""
import argparse

from .io import read_clumps, read_pluto
from .quantities import clump_quantities


def main():
    parser = argparse.ArgumentParser(prog="clump_analysis", description="Quantities of each clump")
    parser.add_argument("-snapshot", type=int, required=True)
    parser.add_argument("-path", default=".", help="folder with the PLUTO files and acc.NNNN.int")
    parser.add_argument("-min_cell", type=int, default=1000, help="smallest clump (default 1000)")
    parser.add_argument("-fout", help="output file (default clumps.NNNN.csv)")
    args = parser.parse_args()

    snap  = read_pluto(args.snapshot, args.path)
    acc   = read_clumps(args.snapshot, snap.rho.shape, args.path)
    table = clump_quantities(snap, acc, args.min_cell)
    fout  = args.fout or f"clumps.{args.snapshot:04d}.csv"
    table.to_csv(fout, float_format="%.6e")
    print(f"{len(table)} clumps, {table['mass'].sum():.3e} Msun, "
          f"SFR = {table['SFR'].sum():.3e} Msun/year -> {fout}")


if __name__ == "__main__":
    main()
