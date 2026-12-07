"""Tests of the conversion between SGUSCHI's tables and ASE."""

from __future__ import annotations

import pytest

pytest.importorskip("ase")

import numpy as np
from ase import Atoms, units

from engines import Adapter
from engines.Driver import Ox, vio
from engines.Engines import Segment, SegmentFromFrames
from EngineToySystem import MakeToyAtoms


def WithVelocities(Structure: Atoms, Seed: int = 1) -> Atoms:
    Random = np.random.RandomState(Seed)
    Structure.set_velocities(Random.normal(0.0, 0.05, (len(Structure), 3)))
    return Structure


def FractionalDifference(A, B) -> float:
    return float(np.abs((np.asarray(A) - np.asarray(B) + 0.5) % 1.0 - 0.5).max())


def TestTablesHaveSguschiForm():
    Structure = WithVelocities(MakeToyAtoms())
    Position, CellDim, Velocity = Adapter.AtomsToTables(Structure)
    assert list(Position.columns) == ["Element", "x", "y", "z"]
    assert list(CellDim.columns) == ["x", "y", "z"] and CellDim.shape == (3, 3)
    assert list(Velocity.columns) == ["Element", "vx", "vy", "vz"]
    Fractional = Position[["x", "y", "z"]].to_numpy()
    assert Fractional.min() >= 0.0 and Fractional.max() < 1.0


def TestRoundTripAtomsTablesAtoms():
    Structure = WithVelocities(MakeToyAtoms())
    Back = Adapter.TablesToAtoms(*Adapter.AtomsToTables(Structure))
    assert Back.get_chemical_symbols() == Structure.get_chemical_symbols()
    assert FractionalDifference(Back.get_scaled_positions(), Structure.get_scaled_positions()) < 1e-12
    np.testing.assert_allclose(Back.get_velocities(), Structure.get_velocities(), rtol=1e-12)
    np.testing.assert_allclose(np.array(Back.cell), np.array(Structure.cell))


def TestVelocityUnitIsAngstromPerFs():
    """The kinetic energy computed from the table in Angstrom per fs equals ASE's."""
    Structure = WithVelocities(MakeToyAtoms())
    _, _, Velocity = Adapter.AtomsToTables(Structure)
    V = Velocity[["vx", "vy", "vz"]].to_numpy()          # Angstrom per fs
    Mass = Structure.get_masses()                         # amu
    # 1 amu * (Angstrom / fs)^2 in eV, from ASE's own unit of time
    AmuAngstromPerFsSquared = 1.0 / units.fs ** 2
    Kinetic = 0.5 * float((Mass[:, None] * V ** 2).sum()) * AmuAngstromPerFsSquared
    assert Kinetic == pytest.approx(Structure.get_kinetic_energy(), rel=1e-12)

    # and against SI: an oxygen atom at 0.01 Angstrom per fs moves at 1000 m/s
    One = Atoms("O", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    One.set_velocities([[0.01 / units.fs, 0.0, 0.0]])
    Joule = 0.5 * 15.999 * 1.66053907e-27 * 1000.0 ** 2
    assert One.get_kinetic_energy() == pytest.approx(Joule / 1.602176634e-19, rel=1e-4)


def TestRoundTripThroughSguschiPoscar(tmp_path):
    """Write with VaspIO.WritePoscar, read with VaspIO.ReadPoscar, same structure."""
    Structure = WithVelocities(MakeToyAtoms())
    Position, CellDim, Velocity = Adapter.AtomsToTables(Structure)
    vio.WritePoscar(tmp_path, Position, CellDim, Velocity)
    Back = Adapter.TablesToAtoms(*vio.ReadPoscar(tmp_path, GiveVelocities=True))
    assert Back.get_chemical_symbols() == Structure.get_chemical_symbols()
    assert FractionalDifference(Back.get_scaled_positions(), Structure.get_scaled_positions()) < 1e-12
    np.testing.assert_allclose(Back.get_velocities(), Structure.get_velocities(), rtol=1e-10)


def TestUngroupedAtomsAreRefusedAndCanBeGrouped():
    Mixed = Atoms("OZrOC", positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]],
                  cell=[8, 8, 8], pbc=True)
    with pytest.raises(ValueError):
        Adapter.AtomsToTables(Mixed)
    Grouped = Adapter.GroupByElement(Mixed)
    assert Grouped.get_chemical_symbols() == ["O", "O", "Zr", "C"]
    np.testing.assert_allclose(Grouped.positions[:, 0], [0, 4, 2, 6])


def TestSegmentBecomesValidOutcarData(tmp_path):
    Frames = []
    for Shift in (0.0, 0.1, 0.2):
        Frame = MakeToyAtoms()
        Frame.positions[:, 0] -= 2.0 + Shift       # some atoms leave the cell on the left
        Frames.append(Frame)
    Seg = SegmentFromFrames(Frames, TimeStepFs=1.5, TargetTemperature=1273.0)
    Seg.Save(tmp_path)
    Data = Adapter.SegmentToOutcarData(Segment.Load(tmp_path))

    Ox.ValidateOutcarData(Data, tmp_path / "OUTCAR")
    assert Data["Temperature"] == 1273.0
    assert Data["TimesFs"] == [1.5, 3.0, 4.5]
    assert len(Data["Positions"]) == len(Data["Energies"]) == 3
    for Table in Data["Positions"]:
        Fractional = Table[["x", "y", "z"]].to_numpy()
        assert Fractional.min() >= 0.0 and Fractional.max() < 1.0
    for Column in ("Step", "EFree", "ETotal", "Temperature", "Pressure"):
        assert Column in Data["Energies"].columns

    # WriteXYZ takes it and writes one block per frame
    XYZPath = tmp_path / "out.xyz"
    vio.WriteXYZ(Data, FilePath=XYZPath)
    Lines = XYZPath.read_text().splitlines()
    assert len(Lines) == 3 * (len(Frames[0]) + 2)
