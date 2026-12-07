"""The controller decides the same on a segment whether it comes from VASP or an engine.

Three segments of a recorded AIMD run (ZrC, 1273 K, run 2, archive ZrC.zip) go through
OxidationStep twice:

    A  the VASP way: the real OUTCAR in the step folder, read by OutcarParser
    B  the engine way: the same frames read with ASE's own OUTCAR reader, stored as a
       Segment, handed over with Driver.CallController

Both start from the same history and the same random seed. The row added to
RateAnalysis.csv, the POSCAR for the next segment and the frames appended to the xyz
file have to agree. The three segments are one where the recorded run added O2, one
where it removed a CO and one where nothing happened, and the decision is also compared
with what the run recorded at the time.

The archive is 5 MB per step folder and is not part of the repository. The tests run
when the environment variable SGUSCHI_AIMD_ZIP names it and are skipped otherwise.

Two things differ from the recorded run and do not matter for the comparison of A and
B: the POSCAR handed to the controller is the last frame of the OUTCAR (the CONTCAR,
one step later, was not kept), and its velocities are those the segment started with.
"""

from __future__ import annotations

import io
import os
import shutil
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("ase")

import numpy as np
import pandas as pd
from ase.io import read

from engines import Adapter, Driver
from engines.Driver import Ox, vio
from engines.Engines import SegmentFromFrames

ZipPath = Path(os.environ.get("SGUSCHI_AIMD_ZIP", ""))
Recorded = "SLUSCHI_Oxidation_Test_25_1273K_10O_2/Dir_VolSearch"
InitO2Count = 10

pytestmark = pytest.mark.skipif(not ZipPath.is_file(), reason="SGUSCHI_AIMD_ZIP does not name the recorded run")

# step folder -> what the recorded run did in it
Cases = {456: "O2 added", 493: "CO removed", 500: "nothing"}


@pytest.fixture(scope="module")
def Archive():
    with zipfile.ZipFile(ZipPath) as Zip:
        Rate = pd.read_csv(io.BytesIO(Zip.read(f"{Recorded}/RateAnalysis.csv")))
        yield Zip, Rate


def HistoryInCurrentFormat(RecordedRate: pd.DataFrame, Folder: int) -> pd.DataFrame:
    """RateAnalysis.csv as the controller wants to find it before it reads Folder.

    The recorded file has an older set of columns, no row for the start, and O2 added
    per step. Its row k belongs to step folder k + 1.
    """
    Past = RecordedRate.iloc[:Folder - 1]
    History = pd.DataFrame({
        "Time (fs)": [0.0] + list(Past["Time (fs)"]),
        "O2 Count": [InitO2Count] + list(Past["O2 Count"]),
        "Smoothed O2 Count": [float(InitO2Count)] + list(Past["Smoothed O2 Count"]),
        "O2 Added": [InitO2Count] + list(InitO2Count + Past["O2 Added"].cumsum()),
        "Gas Removed": "[]",
        "Free Gas Fraction": 1.0,
    })
    assert len(History) == Folder
    return History


def BuildWorkspaces(Root: Path, Folder: int, Archive):
    """Two workspaces with the same history: A with the OUTCAR, B with the Segment."""
    Zip, RecordedRate = Archive

    # the raw files, each in a folder of its own (ASE's OUTCAR reader also opens a
    # POSCAR next to the OUTCAR and stumbles over VASP 6 element labels)
    Raw = Root / "raw"
    (Raw / "outcar").mkdir(parents=True)
    (Raw / "poscar").mkdir()
    (Raw / "outcar" / "OUTCAR").write_bytes(Zip.read(f"{Recorded}/{Folder}/OUTCAR"))
    (Raw / "poscar" / "POSCAR").write_bytes(Zip.read(f"{Recorded}/{Folder}/POSCAR"))

    Parsed = vio.OutcarParser(Raw / "outcar")
    StartPosition, _, StartVelocity = vio.ReadPoscar(Raw / "poscar", GiveVelocities=True)
    StartPosition = vio.FixElementFormatting(StartPosition)
    LastFrame = Parsed["Positions"][-1]
    assert list(LastFrame["Element"]) == list(StartPosition["Element"])
    Velocity = StartVelocity.copy()
    Velocity["Element"] = LastFrame["Element"].to_numpy()

    WorkDirs = {}
    for Name in ("A", "B"):
        RootDir = Root / Name
        WorkDir = RootDir / "TrajA" / "Dir_VolSearch"
        (WorkDir / str(Folder)).mkdir(parents=True)
        (RootDir / "xyz_files").mkdir()
        Driver._WriteKeyValueFile(RootDir / "OxParams", Driver.DefaultOxParams)
        Driver._WriteKeyValueFile(RootDir / "CovalentRadii", Driver.DefaultCovalentRadii)
        HistoryInCurrentFormat(RecordedRate, Folder).to_csv(WorkDir / "RateAnalysis.csv", index=False)
        WorkDirs[Name] = WorkDir

    # A: OUTCAR in the step folder, POSCAR = end of the segment
    shutil.copy2(Raw / "outcar" / "OUTCAR", WorkDirs["A"] / str(Folder) / "OUTCAR")
    vio.WritePoscar(WorkDirs["A"], LastFrame, Parsed["CellVectors"], Velocity)

    # B: the frames through ASE's reader into a Segment. CallController writes the POSCAR.
    Frames = read(Raw / "outcar" / "OUTCAR", index=":", format="vasp-out")
    # SGUSCHI adapts POTIM between jobs (0.6 to 1.7 fs in this run), so take it from the job
    Seg = SegmentFromFrames(Frames, TimeStepFs=Parsed["TimesFs"][0], TargetTemperature=Parsed["Temperature"],
                            FinalVelocities=Velocity[["vx", "vy", "vz"]].to_numpy(dtype=float))
    Seg.Save(WorkDirs["B"] / str(Folder))
    return WorkDirs["A"], WorkDirs["B"], Parsed, Seg


def ReadXYZCoordinates(FilePath: Path):
    """Element and Cartesian coordinates of every frame of an extended xyz file."""
    Lines = FilePath.read_text().splitlines()
    Frames, I = [], 0
    while I < len(Lines):
        N = int(Lines[I])
        Block = [L.split() for L in Lines[I + 2:I + 2 + N]]
        Frames.append(([B[0] for B in Block], np.array([[float(X) for X in B[1:4]] for B in Block])))
        I += N + 2
    return Frames


def FractionalDifference(A, B) -> float:
    return float(np.abs((np.asarray(A, float) - np.asarray(B, float) + 0.5) % 1.0 - 0.5).max())


@pytest.mark.parametrize("Folder", list(Cases), ids=list(Cases.values()))
def TestSameDecisionFromOutcarAndFromSegment(tmp_path, Archive, Folder):
    WorkDirA, WorkDirB, Parsed, Seg = BuildWorkspaces(tmp_path, Folder, Archive)
    RecordedRow = Archive[1].iloc[Folder - 1]
    RecordedBefore = Archive[1].iloc[Folder - 2]

    # the adapter gives the controller the same frames as the OUTCAR parser
    FromSegment = Adapter.SegmentToOutcarData(Seg)
    assert FromSegment["TimesFs"] == pytest.approx(Parsed["TimesFs"])
    assert FromSegment["Temperature"] == Parsed["Temperature"]
    assert len(FromSegment["Positions"]) == len(Parsed["Positions"]) == 80
    for FrameA, FrameB in zip(Parsed["Positions"], FromSegment["Positions"]):
        assert list(FrameA["Element"]) == list(FrameB["Element"])
        assert FractionalDifference(FrameA[["x", "y", "z"]], FrameB[["x", "y", "z"]]) < 1e-12

    np.random.seed(2026)
    Ox.main(WorkDirA)                       # the VASP way
    np.random.seed(2026)
    Driver.CallController(WorkDirB)         # the engine way

    # 1. the row added to RateAnalysis.csv
    RowA = pd.read_csv(WorkDirA / "RateAnalysis.csv").iloc[-1]
    RowB = pd.read_csv(WorkDirB / "RateAnalysis.csv").iloc[-1]
    assert len(pd.read_csv(WorkDirB / "RateAnalysis.csv")) == Folder + 1
    for Column in ("Time (fs)", "O2 Count", "O2 Added"):
        assert RowA[Column] == RowB[Column], Column
    assert RowA["Gas Removed"] == RowB["Gas Removed"]
    assert RowB["Smoothed O2 Count"] == pytest.approx(RowA["Smoothed O2 Count"], abs=1e-12)
    assert RowB["Free Gas Fraction"] == pytest.approx(RowA["Free Gas Fraction"], abs=1e-12)

    # 2. the POSCAR for the next segment
    PositionA, CellA, VelocityA = vio.ReadPoscar(WorkDirA, GiveVelocities=True)
    PositionB, CellB, VelocityB = vio.ReadPoscar(WorkDirB, GiveVelocities=True)
    assert list(PositionA["Element"]) == list(PositionB["Element"])
    np.testing.assert_allclose(CellA.to_numpy(float), CellB.to_numpy(float), atol=1e-12)
    assert FractionalDifference(PositionA[["x", "y", "z"]], PositionB[["x", "y", "z"]]) < 1e-6
    np.testing.assert_allclose(VelocityA[["vx", "vy", "vz"]].to_numpy(float),
                               VelocityB[["vx", "vy", "vz"]].to_numpy(float), atol=1e-12)

    # 3. the frames appended to the trajectory
    FramesA = ReadXYZCoordinates(WorkDirA.parents[1] / "xyz_files" / "TrajA.xyz")
    FramesB = ReadXYZCoordinates(WorkDirB.parents[1] / "xyz_files" / "TrajA.xyz")
    assert len(FramesA) == len(FramesB) == 80
    for (ElementsA, CoordsA), (ElementsB, CoordsB) in zip(FramesA, FramesB):
        assert ElementsA == ElementsB
        np.testing.assert_allclose(CoordsA, CoordsB, atol=2e-8)

    # 4. the same decision as the recorded run took in this folder
    AtomsBefore = len(Seg.Symbols)
    Added = int(RowB["O2 Added"]) - (InitO2Count + int(Archive[1]["O2 Added"].iloc[:Folder - 1].sum()))
    assert Added == int(RecordedRow["O2 Added"])
    CarbonRemoved = Seg.Symbols.count("C") - list(PositionB["Element"]).count("C")
    assert CarbonRemoved == int(RecordedRow["Total C Removed"] - RecordedBefore["Total C Removed"])
    assert RowB["Smoothed O2 Count"] == pytest.approx(RecordedRow["Smoothed O2 Count"], abs=1e-6)
    # The time is not compared with the record. The recorded run gave each segment the
    # POTIM of the INCAR left in its folder, which is the one of the next job (folder 493:
    # OUTCAR 1.0 fs, INCAR 0.9 fs, 72 fs recorded). OxidationStep now takes it from the OUTCAR.
    Expected = {"O2 added": (1, 0), "CO removed": (0, 1), "nothing": (0, 0)}[Cases[Folder]]
    assert (Added, CarbonRemoved) == Expected
    assert len(PositionB) == AtomsBefore + 2 * Added - 2 * CarbonRemoved
