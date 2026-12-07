"""A toy problem through the whole pipeline: SGUSCHI.main from input files to finished runs.

The workspace holds what a user would supply for an engine run: OxParams with
Engine = ase and a Morse potential, CovalentRadii and the POSCAR of a small solid.
Nothing is mocked except the waiting time of the controller and the summary watcher.
SGUSCHI.main prepares two trajectories (vacuum, O2, velocities), starts one engine loop
per trajectory as a separate process, and every segment goes through OxidationStep.

With the settings below the controller has to add one O2 after the first and one after
the second segment, and MaxRuntime ends each run after the third.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("ase")

import pandas as pd

import SGUSCHI as Controller

OxParamsText = """
Temperatures = [300]
NSims = 2
GasRatio = 2
InitO2Count = 1
AtomicRadiusTol = 1.5
O2Tol = 2.5
OSmoothing = 0.5
MaxRuntime = 0.06      # ps: three segments of 20 steps of 1 fs

Engine = ase
EngineCalculator = ase.calculators.morse:MorsePotential
EngineCalculatorArgs = {"epsilon": 2.0, "r0": 1.2, "rho0": 6.0, "rcut1": 1.5, "rcut2": 2.0}
EngineTimeStep = 1.0
EngineSteps = 20
EngineThermostat = langevin
EngineGuard = off      # the toy potential binds Zr and C at 1.2 Angstrom, closer than the check allows
"""


def WriteWorkspace(Root, OxParams=OxParamsText):
    """12 Zr on a simple cubic lattice and 4 C between them, no gas yet."""
    Lines = ["Toy solid", "1.0", "9.6 0 0", "0 6.4 0", "0 0 6.4", "Zr C", "12 4", "Cartesian"]
    for X in (1.6, 4.8, 8.0):
        for Y in (1.6, 4.8):
            for Z in (1.6, 4.8):
                Lines.append("{} {} {}".format(X, Y, Z))
    for Y in (0.0, 3.2):
        for Z in (0.0, 3.2):
            Lines.append("3.2 {} {}".format(Y, Z))
    (Root / "POSCAR").write_text("\n".join(Lines) + "\n", encoding="utf-8")
    (Root / "OxParams").write_text(OxParams, encoding="utf-8")
    (Root / "CovalentRadii").write_text("Zr = 1.45\nC = 0.76\nO = 0.66\n", encoding="utf-8")


def Invoke(monkeypatch, Root, Prepare=False, Dry=False):
    monkeypatch.setattr(Controller, "ParseArgs", lambda: SimpleNamespace(
        workdir=str(Root), prepare_only=Prepare, dry_run=Dry,
    ))
    return Controller.main()


@pytest.fixture(autouse=True)
def FastController(monkeypatch, tmp_path):
    """Poll the engine processes every 0.2 s instead of every 30 s, start no summary
    watcher, and leave the signal handlers of the test process alone."""
    RealSleep = time.sleep
    monkeypatch.setattr(Controller.time, "sleep", lambda Seconds: RealSleep(0.2))
    monkeypatch.setattr(Controller, "SIMULATION_SUMMARY_SCRIPT", tmp_path / "no_watcher.py")
    monkeypatch.setattr(Controller.signal, "signal", lambda *Args: None)


def CountFrames(XYZPath):
    return sum(1 for Line in XYZPath.read_text().splitlines() if Line.startswith("Lattice="))


@pytest.mark.parametrize("Thermostat", ["langevin", "nose-hoover"])
def TestToyProblemRunsFromInputFilesToFinishedTrajectories(tmp_path, monkeypatch, capsys, Thermostat):
    if Thermostat == "nose-hoover":
        pytest.importorskip("ase.md.nose_hoover_chain")     # missing in ASE older than 3.24
    WriteWorkspace(tmp_path, OxParamsText.replace("EngineThermostat = langevin",
                                                  "EngineThermostat = " + Thermostat))
    assert Invoke(monkeypatch, tmp_path) == 0
    Out = capsys.readouterr().out
    assert "engine loop (ase) started" in Out and "volsearch_cont" not in Out

    for Label in ("300_1", "300_2"):
        WorkDir = tmp_path / Label / "Dir_VolSearch"
        Log = (tmp_path / Label / "log.out").read_text()
        assert (WorkDir / "volsearch_is_done").exists(), Log
        assert (WorkDir / "maxruntime_reached").exists()
        assert (WorkDir / "job.exit").read_text().strip() == "0"

        Rate = pd.read_csv(WorkDir / "RateAnalysis.csv")
        assert list(Rate["Time (fs)"]) == [0, 20, 40, 60]
        assert list(Rate["O2 Added"]) == [1, 2, 3, 3]          # cumulative, first row is the start
        assert (Rate["Free Gas Fraction"] == 1).all()
        assert CountFrames(tmp_path / "xyz_files" / "{}.xyz".format(Label)) == 60
        assert (tmp_path / "xyz_files" / "RateAnalysis_{}.csv".format(Label)).exists()
        for Step in ("1", "2", "3"):
            assert (WorkDir / Step / "Segment.npz").exists()

        # 16 atoms of the solid, one O2 from the setup, two added by the controller
        Header = (WorkDir / "POSCAR").read_text().splitlines()[5:7]
        assert dict(zip(Header[0].split(), map(int, Header[1].split()))) == {"Zr": 12, "C": 4, "O": 6}

    # no VASP inputs were needed or made
    assert not list(tmp_path.rglob("INCAR")) and not list(tmp_path.rglob("jobsub"))

    # a second call finds both runs done and starts nothing
    assert Invoke(monkeypatch, tmp_path) == 0
    assert "Nothing to run" in capsys.readouterr().out
    assert CountFrames(tmp_path / "xyz_files" / "300_1.xyz") == 60


def TestRaisedMaxRuntimeContinuesTheRun(tmp_path, monkeypatch):
    """The MaxRuntime resume of the VASP workflow works for engine runs as well."""
    WriteWorkspace(tmp_path, OxParamsText.replace("NSims = 2", "NSims = 1"))
    assert Invoke(monkeypatch, tmp_path) == 0
    WriteWorkspace(tmp_path, OxParamsText.replace("NSims = 2", "NSims = 1").replace("MaxRuntime = 0.06", "MaxRuntime = 0.10"))
    Code = Invoke(monkeypatch, tmp_path)
    Stop = tmp_path / "300_1" / "Dir_VolSearch" / "engine_stopped"
    assert Code == 0, Stop.read_text() if Stop.exists() else (tmp_path / "300_1" / "log.out").read_text()
    Rate = pd.read_csv(tmp_path / "300_1" / "Dir_VolSearch" / "RateAnalysis.csv")
    assert list(Rate["Time (fs)"]) == [0, 20, 40, 60, 80, 100]
    assert CountFrames(tmp_path / "xyz_files" / "300_1.xyz") == 100


def TestPrepareOnlyMakesFoldersAndStartsNothing(tmp_path, monkeypatch):
    WriteWorkspace(tmp_path)
    assert Invoke(monkeypatch, tmp_path, Prepare=True) == 0
    for Label in ("300_1", "300_2"):
        WorkDir = tmp_path / Label / "Dir_VolSearch"
        assert (WorkDir / "POSCAR").exists() and not (WorkDir / "1").exists()
        assert not (WorkDir / "RateAnalysis.csv").exists()


@pytest.mark.parametrize("Old, New, Message", [
    ("MaxRuntime = 0.06", "", "needs MaxRuntime"),
    ("EngineCalculator = ase.calculators.morse:MorsePotential", "", "EngineCalculator must be given"),
    ("Engine = ase", "Engine = lammps", "Engine must be vasp or one of"),
    ("EngineThermostat = langevin", "EngineThermostat = berendsen", "EngineThermostat must be"),
    ("NSims = 2", "NSims = 2\nRelaxation = bulk", "not supported with Engine"),
])
def TestBadEngineSettingsStopBeforeAnythingIsWritten(tmp_path, monkeypatch, capsys, Old, New, Message):
    assert Old in OxParamsText
    WriteWorkspace(tmp_path, OxParamsText.replace(Old, New))
    Before = sorted(P.name for P in tmp_path.iterdir())
    assert Invoke(monkeypatch, tmp_path) == 1
    assert Message in capsys.readouterr().out
    assert sorted(P.name for P in tmp_path.iterdir()) == Before


def TestRefusedSegmentGivesExitCodeTwo(tmp_path, monkeypatch):
    """engines/Run.py reports a run that the sanity check stopped, and does not continue it."""
    from engines import Run

    WriteWorkspace(tmp_path)
    assert Invoke(monkeypatch, tmp_path, Prepare=True) == 0
    WorkDir = tmp_path / "300_1" / "Dir_VolSearch"
    (WorkDir / "engine_stopped").write_text("segment 1, step 10: test", encoding="utf-8")
    assert Run.main([str(WorkDir)]) == 2
    assert not (WorkDir / "1").exists()


def TestWithoutEngineKeyTheVaspPathIsChosen(tmp_path):
    WriteWorkspace(tmp_path, OxParamsText.replace("Engine = ase", ""))
    (tmp_path / "300_1" / "Dir_VolSearch").mkdir(parents=True)
    Command, Name = Controller.LoopCommand(tmp_path / "300_1" / "Dir_VolSearch")
    assert Name == "volsearch_cont" and Command == [str(Controller.VOLSEARCH_CONT)]
