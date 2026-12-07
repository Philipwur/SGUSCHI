"""Conversion between SGUSCHI's tables and ASE.

SGUSCHI passes a structure around as three pandas tables, the way VaspIO reads them
from a POSCAR:

    Position  columns Element, x, y, z      fractional coordinates
    CellDim   3 x 3, columns x, y, z        lattice vectors in Angstrom, one per row
    Velocity  columns Element, vx, vy, vz   Angstrom per fs (the unit VASP writes)

and a finished MD segment as the dictionary that VaspIO.OutcarParser returns. The
functions here go from and to ase.Atoms and build that dictionary from a Segment, so
that OxidationStep can run on force-field MD without knowing it.

Two conventions are enforced here because the controller depends on them:

- Fractional coordinates are wrapped into [0, 1). CalculateGasFraction looks for the
  largest gap between Zr atoms along x and assumes wrapped coordinates.
- Atoms are grouped by element. WritePoscar groups them when it writes, so an
  ungrouped structure would come back from the POSCAR in another order than the
  velocities and frames that belong to it.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from ase import Atoms, units

# Columns of the Energies table of OutcarParser that WriteXYZ and the tests look at.
# The force field has no Nose terms and no pressure, so these stay NaN and WriteXYZ
# leaves them out of the frame header.
EnergyColumns = ["Step", "EFree", "ETotal", "EKin", "ETotMD", "ENoseS", "ENoseKE",
                 "Temperature", "Pressure"]


def IsGroupedByElement(Symbols: Sequence[str]) -> bool:
    """True if every element forms one uninterrupted block."""
    Seen = []
    for Symbol in Symbols:
        if Seen and Symbol == Seen[-1]:
            continue
        if Symbol in Seen:
            return False
        Seen.append(Symbol)
    return True


def GroupByElement(Structure: Atoms) -> Atoms:
    """Return a copy with the atoms grouped by element, in order of first occurrence.

    The order inside an element is kept, so the result equals what WritePoscar followed
    by ReadPoscar would give.
    """
    Symbols = Structure.get_chemical_symbols()
    Order = list(dict.fromkeys(Symbols))
    Index = [I for Element in Order for I, S in enumerate(Symbols) if S == Element]
    return Structure[Index]


def AtomsToTables(Structure: Atoms) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """ase.Atoms -> (Position, CellDim, Velocity) in SGUSCHI's form."""
    Symbols = Structure.get_chemical_symbols()
    if not IsGroupedByElement(Symbols):
        raise ValueError("Atoms are not grouped by element. Call GroupByElement first.")

    Fractional = Structure.get_scaled_positions(wrap=True)
    Position = pd.DataFrame(Fractional, columns=["x", "y", "z"])
    Position.insert(0, "Element", Symbols)

    CellDim = pd.DataFrame(np.array(Structure.cell), columns=["x", "y", "z"])

    # ASE keeps velocities in Angstrom per ASE time unit. One fs is units.fs of those.
    Velocities = Structure.get_velocities()
    if Velocities is None:
        Velocities = np.zeros((len(Structure), 3))
    Velocity = pd.DataFrame(Velocities * units.fs, columns=["vx", "vy", "vz"])
    Velocity.insert(0, "Element", Symbols)
    return Position, CellDim, Velocity


def TablesToAtoms(Position: pd.DataFrame, CellDim: pd.DataFrame,
                  Velocity: Optional[pd.DataFrame] = None) -> Atoms:
    """(Position, CellDim, Velocity) in SGUSCHI's form -> ase.Atoms, periodic in 3D."""
    Symbols = [str(S).strip() for S in Position["Element"]]
    Structure = Atoms(symbols=Symbols,
                      scaled_positions=Position[["x", "y", "z"]].to_numpy(dtype=float),
                      cell=CellDim[["x", "y", "z"]].to_numpy(dtype=float),
                      pbc=True)
    if Velocity is not None:
        if len(Velocity) != len(Position):
            raise ValueError(f"{len(Velocity)} velocities for {len(Position)} atoms.")
        if list(Velocity["Element"].astype(str).str.strip()) != Symbols:
            raise ValueError("Element order of velocities and positions differs.")
        Structure.set_velocities(Velocity[["vx", "vy", "vz"]].to_numpy(dtype=float) / units.fs)
    return Structure


def SegmentToOutcarData(Segment) -> dict:
    """A Segment (see Engines) -> the dictionary that VaspIO.OutcarParser returns.

    Frame i of the segment is the structure after step i + 1, so its time inside the
    segment is (i + 1) * time step. OutcarParser uses the same formula.
    """
    NFrames = len(Segment.Fractional)
    Symbols = list(Segment.Symbols)

    Positions = []
    for Frame in Segment.Fractional:
        Table = pd.DataFrame(np.asarray(Frame, dtype=float) % 1.0, columns=["x", "y", "z"])
        Table.insert(0, "Element", Symbols)
        Positions.append(Table)

    def Column(Values):
        if Values is None:
            return np.full(NFrames, np.nan)
        return np.asarray(Values, dtype=float)

    EPot, EKin = Column(Segment.EPot), Column(Segment.EKin)
    Energies = pd.DataFrame({
        "Step": np.arange(1, NFrames + 1, dtype=float),
        "EFree": EPot,                 # the model has one energy, no smearing term
        "ETotal": EPot,
        "EKin": EKin,
        "ETotMD": EPot + EKin,
        "ENoseS": np.nan,
        "ENoseKE": np.nan,
        "Temperature": Column(Segment.Temperature),
        "Pressure": np.nan,
    })[EnergyColumns]

    return {
        "Temperature": float(Segment.TargetTemperature),
        "TimesFs": [(I + 1) * float(Segment.TimeStepFs) for I in range(NFrames)],
        "Energies": Energies,
        "Positions": Positions,
        "CellVectors": pd.DataFrame(np.asarray(Segment.Cell, dtype=float),
                                    columns=["x", "y", "z"]),
    }
