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


def WriteStartStructures(Root, Labels, Folder="Starts"):
    """One start structure per trajectory: the toy solid in a cell three times as long, one O2 in the gap."""
    from ase import Atoms
    from ase.io import write

    Solid = [(X, Y, Z) for X in (1.6, 4.8, 8.0) for Y in (1.6, 4.8) for Z in (1.6, 4.8)]
    Carbon = [(3.2, Y, Z) for Y in (0.0, 3.2) for Z in (0.0, 3.2)]
    (Root / Folder).mkdir()
    Written = {}
    for Number, Label in enumerate(Labels):
        Gas = [(19.0 + Number, 3.2, 2.6), (19.0 + Number, 3.2, 3.8)]
        Structure = Atoms("Zr12C4O2", positions=Solid + Carbon + Gas, cell=[28.8, 6.4, 6.4], pbc=True)
        write(str(Root / Folder / (Label + ".xyz")), Structure)
        Written[Label] = Structure
    return Written


StartOxParams = OxParamsText + "EngineStartStructures = Starts\nEngineSeed = 7\n"


def TestSuppliedStartStructuresAreUsed(tmp_path, monkeypatch):
    """With EngineStartStructures each trajectory starts from its own file, and no POSCAR of the solid is needed."""
    import numpy as np
    from engines import Driver

    Velocities = []
    for Name in ("A", "B"):
        Root = tmp_path / Name
        Root.mkdir()
        WriteWorkspace(Root, StartOxParams)
        (Root / "POSCAR").unlink()
        Written = WriteStartStructures(Root, ["300_1", "300_2"])
        assert Invoke(monkeypatch, Root, Prepare=True) == 0
        for Label, Structure in Written.items():
            Made = Driver.ReadCurrentAtoms(Root / Label / "Dir_VolSearch")
            assert Made.get_chemical_symbols() == Structure.get_chemical_symbols()
            assert np.allclose(Made.get_positions(), Structure.get_positions(), atol=1e-6)
            assert np.allclose(np.array(Made.cell), np.array(Structure.cell))
        Velocities.append([Driver.ReadCurrentAtoms(Root / L / "Dir_VolSearch").get_velocities() for L in ("300_1", "300_2")])
    # EngineSeed: the same OxParams gives the same velocities again, and each trajectory has its own
    assert np.allclose(Velocities[0][0], Velocities[1][0]) and np.allclose(Velocities[0][1], Velocities[1][1])
    assert not np.allclose(Velocities[0][0], Velocities[0][1])
    assert np.any(Velocities[0][0])

    # the runs go through the controller like any other
    assert Invoke(monkeypatch, tmp_path / "A") == 0
    assert CountFrames(tmp_path / "A" / "xyz_files" / "300_1.xyz") == 60


def TestStartStructureWithTheWrongGasIsRefused(tmp_path, monkeypatch, capsys):
    """The controller counts O2 from InitO2Count, so a start file that holds another number stops the setup."""
    WriteWorkspace(tmp_path, StartOxParams.replace("InitO2Count = 1", "InitO2Count = 2"))
    WriteStartStructures(tmp_path, ["300_1", "300_2"])
    with pytest.raises(SystemExit):
        Invoke(monkeypatch, tmp_path, Prepare=True)
    assert "holds 1 O2 molecules, InitO2Count is 2" in capsys.readouterr().out
    assert not (tmp_path / "300_1").exists() and not (tmp_path / "300_2").exists()


def TestMissingStartStructureIsRefused(tmp_path, monkeypatch, capsys):
    WriteWorkspace(tmp_path, StartOxParams)
    WriteStartStructures(tmp_path, ["300_1"])
    with pytest.raises(SystemExit):
        Invoke(monkeypatch, tmp_path, Prepare=True)
    assert "expected one file 300_2.<extension>" in capsys.readouterr().out
    assert not (tmp_path / "300_1").exists()


def TestMaxHoursPausesTheRunAndTheNextCallContinues(tmp_path, monkeypatch, capsys):
    """EngineMaxHours leaves the loop between two segments. That is a pause, not a failure, and not the end."""
    Single = OxParamsText.replace("NSims = 2", "NSims = 1")
    WriteWorkspace(tmp_path, Single + "EngineMaxHours = 0.000000001\n")
    assert Invoke(monkeypatch, tmp_path) == 0
    assert "paused after EngineMaxHours" in capsys.readouterr().out
    WorkDir = tmp_path / "300_1" / "Dir_VolSearch"
    assert (WorkDir / "job.exit").read_text().strip() == "3"
    assert not (WorkDir / "volsearch_is_done").exists()
    assert CountFrames(tmp_path / "xyz_files" / "300_1.xyz") < 60 if (tmp_path / "xyz_files" / "300_1.xyz").exists() else True

    WriteWorkspace(tmp_path, Single)
    assert Invoke(monkeypatch, tmp_path) == 0
    assert (WorkDir / "volsearch_is_done").exists()
    assert CountFrames(tmp_path / "xyz_files" / "300_1.xyz") == 60


def TestThermostatTimeConstantComesFromOxParams():
    from engines import Driver

    Base = {"Engine": "ase", "EngineCalculator": "ase.calculators.morse:MorsePotential", "MaxRuntime": "1"}
    assert Driver.BuildEngine(Base, 300.0).DampingSteps == 40.0
    assert Driver.BuildEngine(dict(Base, EngineThermostatSteps="9"), 300.0).DampingSteps == 9.0
    with pytest.raises(ValueError, match="EngineThermostatSteps"):
        Driver.CheckEngineParams(dict(Base, EngineThermostatSteps="0"))
    assert Driver.BuildEngine(Base, 300.0).ChainLength == 3
    assert Driver.BuildEngine(dict(Base, EngineThermostatChain="1"), 300.0).ChainLength == 1
    with pytest.raises(ValueError, match="EngineThermostatChain"):
        Driver.CheckEngineParams(dict(Base, EngineThermostatChain="0"))


def TestWithoutEngineKeyTheVaspPathIsChosen(tmp_path):
    WriteWorkspace(tmp_path, OxParamsText.replace("Engine = ase", ""))
    (tmp_path / "300_1" / "Dir_VolSearch").mkdir(parents=True)
    Command, Name = Controller.LoopCommand(tmp_path / "300_1" / "Dir_VolSearch")
    assert Name == "volsearch_cont" and Command == [str(Controller.VOLSEARCH_CONT)]
