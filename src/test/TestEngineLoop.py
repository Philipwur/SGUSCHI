"""Tests of the loop on a toy system: MD segment, SGUSCHI controller, restart, stop.

The toy system has 12 Zr, 4 C and one O2 molecule under one Morse potential. With the
settings in EngineToySystem.ToyOxParams the controller has to add one O2 after the first
segment and one after the second, and none after that.
"""

from __future__ import annotations

import pytest

pytest.importorskip("ase")

import numpy as np
import pandas as pd

from engines import Driver
from engines.Engines import AseEngine, Segment
from EngineToySystem import MakeToyAtoms, MakeToyCalculator, ToyOxParams

Steps = 20          # MD steps per segment
TimeStepFs = 1.0


def MakeEngine(Thermostat="none", Seed=3):
    return AseEngine(MakeToyCalculator(), TemperatureK=300.0, TimeStepFs=TimeStepFs,
                     Thermostat=Thermostat, Seed=Seed)


def MakeWorkspace(Root, OxParams=None):
    return Driver.SetUpWorkspace(Root, "TrajA", MakeToyAtoms(), OxParams=OxParams or ToyOxParams,
                                 TemperatureK=300.0, Seed=7)


class CountingEngine:
    """Passes Run on to another engine and counts the calls."""

    def __init__(self, Inner):
        self.Inner, self.Calls = Inner, 0

    def Run(self, Structure, NSteps):
        self.Calls += 1
        return self.Inner.Run(Structure, NSteps)


def CountXYZFrames(Path, AtomsPerFrame=None):
    return sum(1 for Line in Path.read_text().splitlines() if Line.startswith("Lattice="))


@pytest.fixture
def FixedRandom():
    """The controller draws O2 sites and velocities from numpy's global generator."""
    np.random.seed(12345)


def TestThreeSegments(tmp_path, FixedRandom):
    WorkDir = MakeWorkspace(tmp_path)
    Reason = Driver.RunTrajectory(WorkDir, MakeEngine(), StepsPerSegment=Steps, MaxSegments=3)
    assert Reason == "segments"

    Rate = pd.read_csv(WorkDir / "RateAnalysis.csv")
    assert list(Rate["Time (fs)"]) == [0, 20, 40, 60]
    assert list(Rate["O2 Added"]) == [1, 2, 3, 3]          # cumulative, first row is the start
    assert list(Rate["O2 Count"]) == [1, 2, 3, 3]
    assert (Rate["Free Gas Fraction"] == 1).all()
    assert (tmp_path / "xyz_files" / "RateAnalysis_TrajA.csv").exists()

    for Step in (1, 2, 3):
        Seg = Segment.Load(WorkDir / str(Step))
        assert Seg.Fractional.shape[0] == Steps
        assert (WorkDir / str(Step) / "POSCAR").exists()
    # atoms per segment: 18 at the start, then two more after each O2 added
    assert [len(Segment.Load(WorkDir / str(S)).Symbols) for S in (1, 2, 3)] == [18, 20, 22]

    Now = Driver.ReadCurrentAtoms(WorkDir)
    assert Now.get_chemical_symbols() == ["O"] * 6 + ["Zr"] * 12 + ["C"] * 4
    assert np.any(Now.get_velocities())
    assert CountXYZFrames(tmp_path / "xyz_files" / "TrajA.xyz") == 3 * Steps

    Log = pd.read_csv(WorkDir / Driver.LogName)
    assert list(Log["Step"]) == [1, 2, 3] and list(Log["MDSteps"]) == [Steps] * 3


def TestHandOverIsContinuous(tmp_path, FixedRandom):
    """A segment starts exactly where the POSCAR left it and the POSCAR after a segment
    without O2 added or gas removed is the last frame of that segment."""
    WorkDir = MakeWorkspace(tmp_path)
    Driver.RunTrajectory(WorkDir, MakeEngine(), StepsPerSegment=Steps, MaxSegments=3)
    Last = Segment.Load(WorkDir / "3")
    Now = Driver.ReadCurrentAtoms(WorkDir)
    Difference = np.abs((Now.get_scaled_positions() - Last.Fractional[-1] + 0.5) % 1.0 - 0.5).max()
    assert Difference < 1e-12
    np.testing.assert_allclose(Now.get_velocities(), Last.FinalAtoms().get_velocities(), rtol=1e-10)


def TestConstantEnergyWithoutThermostat(tmp_path):
    """Sanity of the engine: velocity Verlet keeps the total energy of the toy system.

    Over 50 steps, before slab atoms drift into each other's range.
    """
    Engine = MakeEngine()
    WorkDir = MakeWorkspace(tmp_path)
    Seg = Engine.Run(Driver.ReadCurrentAtoms(WorkDir), 50)
    Total = Seg.EPot + Seg.EKin
    assert np.ptp(Total) < 1e-3                              # eV in total
    assert Seg.Temperature.max() < 600.0                     # K, started at 300 K
    assert np.isfinite(Seg.Temperature).all()


def TestRestartContinues(tmp_path, FixedRandom):
    WorkDir = MakeWorkspace(tmp_path)
    Driver.RunTrajectory(WorkDir, MakeEngine(), StepsPerSegment=Steps, MaxSegments=2)
    assert Driver.NextStep(WorkDir) == 3
    Driver.RunTrajectory(WorkDir, MakeEngine(), StepsPerSegment=Steps, MaxSegments=1)   # a new process
    Rate = pd.read_csv(WorkDir / "RateAnalysis.csv")
    assert list(Rate["Time (fs)"]) == [0, 20, 40, 60]
    assert list(Rate["O2 Added"]) == [1, 2, 3, 3]
    assert CountXYZFrames(tmp_path / "xyz_files" / "TrajA.xyz") == 3 * Steps


def TestFinishedSegmentIsNotRerun(tmp_path, FixedRandom):
    """Killed after the MD of a segment and before the controller: only the controller
    runs on restart."""
    WorkDir = MakeWorkspace(tmp_path)
    assert Driver.RunSegment(WorkDir, MakeEngine(), Steps) is True
    assert not (WorkDir / "RateAnalysis.csv").exists()

    Engine = CountingEngine(MakeEngine())
    Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=Steps, MaxSegments=1)
    assert Engine.Calls == 0
    assert len(pd.read_csv(WorkDir / "RateAnalysis.csv")) == 2
    assert CountXYZFrames(tmp_path / "xyz_files" / "TrajA.xyz") == Steps


def TestMaxRuntimeStops(tmp_path, FixedRandom):
    """MaxRuntime of OxParams ends the run through the volsearch_is_done file."""
    WorkDir = MakeWorkspace(tmp_path, OxParams={**ToyOxParams, "MaxRuntime": 0.04})   # ps
    Engine = CountingEngine(MakeEngine())
    assert Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=Steps, MaxSegments=10) == "done"
    assert Engine.Calls == 2
    assert (WorkDir / "volsearch_is_done").exists() and (WorkDir / "maxruntime_reached").exists()
    assert Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=Steps) == "done"
    assert Engine.Calls == 2


def TestOutcarParserIsPutBack(tmp_path, FixedRandom):
    Original = Driver.vio.OutcarParser
    WorkDir = MakeWorkspace(tmp_path)
    Driver.RunTrajectory(WorkDir, MakeEngine(), StepsPerSegment=Steps, MaxSegments=1)
    assert Driver.vio.OutcarParser is Original


def TestLangevinSegment(tmp_path, FixedRandom):
    WorkDir = MakeWorkspace(tmp_path)
    Driver.RunTrajectory(WorkDir, MakeEngine(Thermostat="langevin"), StepsPerSegment=Steps, MaxSegments=1)
    Seg = Segment.Load(WorkDir / "1")
    assert np.isfinite(Seg.Temperature).all() and Seg.TargetTemperature == 300.0


def TestNoseHooverChainSegments(tmp_path, FixedRandom):
    """The default thermostat. The class is missing in ASE older than 3.24."""
    pytest.importorskip("ase.md.nose_hoover_chain")
    WorkDir = MakeWorkspace(tmp_path)
    Engine = MakeEngine(Thermostat="nose-hoover")
    assert Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=Steps, MaxSegments=3) == "segments"
    assert len(pd.read_csv(WorkDir / "RateAnalysis.csv")) == 4
    for Step in ("1", "2", "3"):
        Seg = Segment.Load(WorkDir / Step)
        assert np.isfinite(Seg.Temperature).all() and Seg.TargetTemperature == 300.0
        assert 100.0 < Seg.Temperature.mean() < 900.0


def TestGuardLetsAGoodRunPass(tmp_path, FixedRandom):
    WorkDir = MakeWorkspace(tmp_path)
    Reason = Driver.RunTrajectory(WorkDir, MakeEngine(), StepsPerSegment=Steps, MaxSegments=2,
                                  Guard=Driver.Guard())
    assert Reason == "segments" and not (WorkDir / Driver.StopName).exists()
    assert len(pd.read_csv(WorkDir / "RateAnalysis.csv")) == 3


def TestGuardStopsBeforeTheController(tmp_path, FixedRandom):
    """A limit that the O2 bond itself breaks: the segment is kept, nothing else happens."""
    WorkDir = MakeWorkspace(tmp_path)
    Engine = CountingEngine(MakeEngine())
    Strict = Driver.Guard(CloseFactor=1.0)          # O-O limit 1.32 Angstrom, the bond is 1.2
    assert Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=Steps, Guard=Strict) == "guard"
    Text = (WorkDir / Driver.StopName).read_text()
    assert Text.startswith("segment 1, step 10: O0 and O1 are")
    assert (WorkDir / "1" / Segment.FileName).exists()
    assert not (WorkDir / "RateAnalysis.csv").exists()
    assert not (tmp_path / "xyz_files" / "TrajA.xyz").exists()
    assert Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=Steps, Guard=Strict) == "guard"
    assert Engine.Calls == 1


def TestGuardSeesTemperature(tmp_path):
    WorkDir = MakeWorkspace(tmp_path)
    Seg = MakeEngine().Run(Driver.ReadCurrentAtoms(WorkDir), Steps)
    Seg.TargetTemperature = 2000.0                  # the toy system is at about 300 K
    Reason = Driver.Guard().Check(Seg, Driver.DefaultCovalentRadii)
    assert "temperature" in Reason and "outside 600 to 6000 K" in Reason


def TestExistingWorkspaceIsNotOverwritten(tmp_path):
    MakeWorkspace(tmp_path)
    with pytest.raises(FileExistsError):
        MakeWorkspace(tmp_path)
