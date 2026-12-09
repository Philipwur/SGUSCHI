"""The cell update of the engine path: the same sums as PressureAvg and DetermineSize of
the VASP path (src/dependencies/SLUSCHI_mod), and a toy run with the update switched on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engines import Driver
from engines.Engines import Segment

from TestEnginePipeline import FastController, Invoke, OxParamsText, WriteWorkspace  # noqa: F401

# The Morse potential of the other engine tests gives no stress, Lennard-Jones does.
Morse = [Line for Line in OxParamsText.splitlines() if Line.startswith("EngineCalculator")]
StressParamsText = OxParamsText.replace(Morse[0], "EngineCalculator = ase.calculators.lj:LennardJones").replace(
    Morse[1], 'EngineCalculatorArgs = {"sigma": 1.07, "epsilon": 0.5, "rc": 2.0}')
assert len(Morse) == 2 and "LennardJones" in StressParamsText and "sigma" in StressParamsText


def DetermineSize(Lattice, Rows, NAvg, Factor):
    """DetermineSize.f90 written out with its loops."""
    NWork = len(Rows)

    def Avg(Column):
        Total = 0.0
        for I in range(1, NAvg + 1):
            if NWork - NAvg + I > 0:
                Total += Rows[NWork - NAvg + I - 1][Column]
        return Total / min(NAvg, NWork)

    Scal = np.zeros((3, 3))
    Scal[0, 0], Scal[1, 1], Scal[2, 2] = Avg(0), Avg(1), Avg(2)
    Scal[0, 1] = Scal[1, 0] = Avg(3)
    Scal[1, 2] = Scal[2, 1] = Avg(4)
    Scal[0, 2] = Scal[2, 0] = Avg(5)
    Scal = Scal / Factor + np.eye(3)
    New = np.zeros((3, 3))
    for I in range(3):
        for J in range(3):
            for K in range(3):
                New[I, J] += Lattice[I][K] * Scal[K, J]
    return New


@pytest.mark.parametrize("NRows", [1, 2, 3, 7])
def TestPredictCellGivesTheLatticeOfDetermineSize(NRows):
    Random = np.random.RandomState(NRows)
    Lattice = np.array([[42.4, 0.1, 0.0], [0.0, 9.43, 0.2], [0.3, 0.0, 9.45]])
    Rows = Random.normal(0.0, 20.0, (NRows, 6))
    New = Driver.PredictCell(Lattice, Rows, Average=3, Factor=3000000.0)
    assert np.allclose(New, DetermineSize(Lattice, Rows, 3, 3000000.0), rtol=0, atol=1e-12)


def TestTenKbarLengthensAnAxisByThePressureOverTheFactor():
    New = Driver.PredictCell(np.diag([10.0, 20.0, 30.0]), [[0.0, 10.0, -6.0, 0.0, 0.0, 0.0]], Average=3, Factor=3000000.0)
    assert np.allclose(np.diag(New), [10.0, 20.0 * (1 + 10.0 / 3e6), 30.0 * (1 - 6.0 / 3e6)])


def ToySegment(Stress, Temperature=1273.0, Atoms=4):
    return Segment(Symbols=["Zr"] * Atoms, Cell=np.diag([10.0, 20.0, 30.0]), Fractional=np.zeros((len(Stress), Atoms, 3)),
                   TimeStepFs=1.0, TargetTemperature=Temperature, FinalVelocities=np.zeros((Atoms, 3)), Stress=np.array(Stress))


def TestSegmentPressureIsMeanStressPlusKineticMinusTarget():
    # ASE order xx yy zz yz xz xy, eV per cubic Angstrom, positive = tensile
    Seg = ToySegment([[-0.002, 0.0, 0.001, 0.0003, 0.0002, 0.0001], [0.0, 0.0, 0.001, 0.0003, 0.0002, 0.0001]])
    Kinetic = 1.380649e-23 * 1273.0 * 4 / 6000.0 * 1.0e22
    Pressure = Driver.SegmentPressure(Seg, TargetKbar=2.0)
    Kbar = 1602.1766208
    assert np.allclose(Pressure, [0.001 * Kbar + Kinetic - 2.0, Kinetic - 2.0, -0.001 * Kbar + Kinetic - 2.0,
                                  -0.0001 * Kbar, -0.0003 * Kbar, -0.0002 * Kbar])


def TestKineticPressureIsTheOneOfVolsearchCont():
    # volsearch_cont: k T / (volume per ion) with k = 1.38e-23 J/K and a factor 1e22 from J per cubic Angstrom to kbar
    Seg = ToySegment([[0.0] * 6], Temperature=1273.0, Atoms=142)
    Seg.Cell = np.diag([42.40, 9.46, 9.46])
    VolumePerIon = 42.40 * 9.46 * 9.46 / 142
    assert Driver.SegmentPressure(Seg)[0] == pytest.approx(1.38e-23 * 1273.0 / VolumePerIon * 1.0e22, rel=1e-3)
    assert 6.0 < Driver.SegmentPressure(Seg)[0] < 7.0


def TestSegmentWithoutStressIsRefused():
    Seg = ToySegment([[0.0] * 6]); Seg.Stress = None
    with pytest.raises(ValueError, match="no stress"):
        Driver.SegmentPressure(Seg)


@pytest.mark.parametrize("Key, Message", [("EngineCellUpdate = maybe", "on or off"), ("EngineCellUpdate = on\nEngineCellAverage = 0", "EngineCellAverage"),
                                          ("EngineCellUpdate = on\nEngineCellFactor = 0", "EngineCellFactor")])
def TestBadCellSettingsAreRefused(Key, Message):
    Params = dict(Line.split(" = ") for Line in Key.splitlines())
    with pytest.raises(ValueError, match=Message):
        Driver.CellUpdateOf(Params)


def TestCellUpdateIsOffByDefault():
    assert Driver.CellUpdateOf({}) is None
    assert Driver.CellUpdateOf({"EngineCellUpdate": "on"}) == {"Target": 0.0, "Average": 3, "Factor": 3000000.0}


def TestToyRunWithCellUpdateFollowsItsOwnPressure(tmp_path, monkeypatch):
    WriteWorkspace(tmp_path, StressParamsText + "EngineCellUpdate = on\nEngineCellFactor = 30000\nEngineCellAverage = 2\n")
    assert Invoke(monkeypatch, tmp_path) == 0
    for Label in ("300_1", "300_2"):
        Work = tmp_path / Label / "Dir_VolSearch"
        History = pd.read_csv(Work / Driver.CellHistoryName)
        assert list(History["Step"]) == list(range(1, len(History) + 1)) and len(History) >= 2
        Pressures = History[["PXX", "PYY", "PZZ", "PXY", "PYZ", "PZX"]].to_numpy()
        First, Second, Third = (Segment.Load(Work / str(Step)) for Step in (1, 2, 3))
        assert First.Stress.shape == (20, 6)
        assert np.allclose(Pressures[0], Driver.SegmentPressure(First))
        assert np.allclose(Second.Cell, Driver.PredictCell(First.Cell, Pressures[:1], 2, 30000.0), atol=2e-6)
        assert np.allclose(Third.Cell, Driver.PredictCell(Second.Cell, Pressures[:2], 2, 30000.0), atol=2e-6)
        assert not np.allclose(Second.Cell, First.Cell, atol=1e-5)


def TestCalculatorWithoutStressIsRefusedWhenTheCellUpdateIsOn():
    Params = {"Engine": "ase", "EngineCalculator": "ase.calculators.morse:MorsePotential", "MaxRuntime": "1", "EngineThermostat": "langevin"}
    assert Driver.BuildEngine(Params, 300.0).RecordStress is False
    with pytest.raises(ValueError, match="gives the stress"):
        Driver.BuildEngine({**Params, "EngineCellUpdate": "on"}, 300.0)


def TestWithoutCellUpdateTheCellStaysAndNoStressIsStored(tmp_path, monkeypatch):
    WriteWorkspace(tmp_path)
    assert Invoke(monkeypatch, tmp_path) == 0
    Work = tmp_path / "300_1" / "Dir_VolSearch"
    assert not (Work / Driver.CellHistoryName).exists()
    First, Third = Segment.Load(Work / "1"), Segment.Load(Work / "3")
    assert First.Stress is None and np.array_equal(First.Cell, Third.Cell)


def TestUpdateCellTwiceForOneSegmentGivesTheSameFiles(tmp_path, monkeypatch):
    WriteWorkspace(tmp_path, StressParamsText.replace("MaxRuntime = 0.06", "MaxRuntime = 0.04") + "EngineCellUpdate = on\nEngineCellFactor = 30000\n")
    assert Invoke(monkeypatch, tmp_path) == 0
    Work = tmp_path / "300_1" / "Dir_VolSearch"
    Settings = {"Target": 0.0, "Average": 3, "Factor": 30000.0}
    Seg = Segment.Load(Work / "1")
    A = Driver.UpdateCell(Work, Seg, 1, Settings); TextA = (Work / Driver.CellHistoryName).read_text()
    B = Driver.UpdateCell(Work, Seg, 1, Settings); TextB = (Work / Driver.CellHistoryName).read_text()
    assert np.array_equal(A, B) and TextA == TextB and len(pd.read_csv(Work / Driver.CellHistoryName)) == 1


def TestSecondRowIsAddedAtTheEndWithoutReplacingTheFile(tmp_path, monkeypatch):
    WriteWorkspace(tmp_path, StressParamsText + "EngineCellUpdate = on\nEngineCellFactor = 30000\n")
    assert Invoke(monkeypatch, tmp_path) == 0
    Work = tmp_path / "300_1" / "Dir_VolSearch"
    Settings = {"Target": 0.0, "Average": 3, "Factor": 30000.0}
    Before = (Work / Driver.CellHistoryName).read_text()
    assert len(pd.read_csv(Work / Driver.CellHistoryName)) == 2

    def NoReplace(*Args):
        raise AssertionError("the history file was replaced")
    monkeypatch.setattr(Driver.Path, "replace", NoReplace)
    Driver.UpdateCell(Work, Segment.Load(Work / "3"), 3, Settings)
    After = (Work / Driver.CellHistoryName).read_text()
    assert After.startswith(Before) and list(pd.read_csv(Work / Driver.CellHistoryName)["Step"]) == [1, 2, 3]
    assert not (Work / (Driver.CellHistoryName + ".tmp")).exists()


def TestAddedRowReadsLikeARowOfAWholeFile(tmp_path, monkeypatch):
    WriteWorkspace(tmp_path, StressParamsText + "EngineCellUpdate = on\nEngineCellFactor = 30000\n")
    assert Invoke(monkeypatch, tmp_path) == 0
    Work = tmp_path / "300_1" / "Dir_VolSearch"
    Settings = {"Target": 0.0, "Average": 3, "Factor": 30000.0}
    Seg = Segment.Load(Work / "2")
    Driver.UpdateCell(Work, Seg, 2, Settings)      # rows 1 and 2, file replaced
    Whole = (Work / Driver.CellHistoryName).read_text()
    Driver.UpdateCell(Work, Segment.Load(Work / "1"), 1, Settings)    # row 1 alone
    Driver.UpdateCell(Work, Seg, 2, Settings)      # row 2 added at the end
    assert (Work / Driver.CellHistoryName).read_text() == Whole


def TestRefusedWriteIsTriedAgain(monkeypatch):
    Calls = []

    def Action():
        Calls.append(1)
        if len(Calls) < 3:
            raise PermissionError(13, "Permission denied")
        return "written"
    monkeypatch.setattr(Driver, "FilePauseSeconds", 0.01)
    assert Driver._Patiently(Action) == "written" and len(Calls) == 3

    monkeypatch.setattr(Driver, "FileWaitSeconds", 0.05)

    def Never():
        raise PermissionError(13, "Permission denied")
    with pytest.raises(PermissionError):
        Driver._Patiently(Never)


def TestCellUpdateLeftOutByAnInterruptionIsMadeOnTheNextStart(tmp_path, monkeypatch):
    """The run stops after the controller call of segment 2 and before its cell update."""
    WriteWorkspace(tmp_path, StressParamsText.replace("NSims = 2", "NSims = 1") + "EngineCellUpdate = on\nEngineCellFactor = 30000\n")
    assert Invoke(monkeypatch, tmp_path, Prepare=True) == 0
    Work = tmp_path / "300_1" / "Dir_VolSearch"
    Params = Driver.vio.ReadKeyValueFile(tmp_path / "OxParams")
    Settings = Driver.CellUpdateOf(Params)
    RealUpdate = Driver.UpdateCell

    def Interrupted(WorkDir, Seg, Step, Settings):
        if Step == 2:
            raise PermissionError(13, "Permission denied")
        return RealUpdate(WorkDir, Seg, Step, Settings)
    monkeypatch.setattr(Driver, "UpdateCell", Interrupted)
    with pytest.raises(PermissionError):
        Driver.RunTrajectory(Work, Driver.BuildEngine(Params, 300.0), 20, CellUpdate=Settings)
    assert Driver.NextStep(Work) == 3 and list(pd.read_csv(Work / Driver.CellHistoryName)["Step"]) == [1]
    Second = Segment.Load(Work / "2")
    assert np.allclose(Driver.ReadCurrentAtoms(Work).cell.array, Second.Cell, atol=2e-6)

    monkeypatch.setattr(Driver, "UpdateCell", RealUpdate)
    assert Driver.RunTrajectory(Work, Driver.BuildEngine(Params, 300.0), 20, CellUpdate=Settings) == "done"
    History = pd.read_csv(Work / Driver.CellHistoryName)
    assert list(History["Step"]) == [1, 2]
    Pressures = History[["PXX", "PYY", "PZZ", "PXY", "PYZ", "PZX"]].to_numpy()
    assert np.allclose(Pressures[1], Driver.SegmentPressure(Second))
    Third = Segment.Load(Work / "3")
    assert np.allclose(Third.Cell, Driver.PredictCell(Second.Cell, Pressures, 3, 30000.0), atol=2e-6)
    assert not np.allclose(Third.Cell, Second.Cell, atol=1e-5)
    assert Driver.CatchUpCell(Work, Settings) is False
