"""Reading PLUTO snapshots and the output of ParallelClumpFind."""
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Snapshot:
    """Uniform Cartesian grid and gas variables in code units; arrays are ordered [z, y, x]."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    rho: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray
    prs: np.ndarray

    @property
    def cell(self):
        """Cell size along x, y and z."""
        return tuple((q[-1] - q[0])/(len(q) - 1) for q in (self.x, self.y, self.z))


def read_grid(path="."):
    """Cell centers along x, y and z from the grid.out file of PLUTO."""
    with open(os.path.join(path, "grid.out")) as f:
        lines = [line.split() for line in f if not line.startswith("#")]
    centers = []
    while lines:
        n = int(lines[0][0])
        faces = np.array(lines[1:n+1], dtype=float)   # number, left face, right face
        width = faces[:, 2] - faces[:, 1]
        if n < 2 or not np.allclose(width, width[0], rtol=1e-3):
            raise ValueError("only uniform 3D grids are supported")
        centers.append(0.5*(faces[:, 1] + faces[:, 2]))
        lines = lines[n+1:]
    return centers


def read_pluto(snapshot, path="."):
    """Read data.NNNN.flt; the names of its variables are taken from flt.out."""
    with open(os.path.join(path, "flt.out")) as f:
        entry = [line.split() for line in f if line.split()[:1] == [str(snapshot)]]
    if not entry:
        raise ValueError(f"snapshot {snapshot} is not listed in flt.out")
    mode, endian, names = entry[-1][4], entry[-1][5], entry[-1][6:]
    if mode != "single_file":
        raise ValueError("only single_file output is supported")

    x, y, z = read_grid(path)
    data = np.memmap(os.path.join(path, f"data.{snapshot:04d}.flt"), mode="r",
                     dtype="<f4" if endian == "little" else ">f4",
                     shape=(len(names), len(z), len(y), len(x)))
    return Snapshot(x, y, z, *(data[names.index(v)] for v in ("rho", "vx1", "vx2", "vx3", "prs")))


def read_clumps(snapshot, shape, path="."):
    """Clump number of each cell from acc.NNNN.int; -1 is no clump. The shape is (nz, ny, nx)."""
    return np.fromfile(os.path.join(path, f"acc.{snapshot:04d}.int"), "<i4").reshape(shape)
