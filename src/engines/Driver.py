"""The oxidation loop with an MD engine in place of the VASP job.

In SGUSCHI the csh script volsearch_cont submits a VASP job of NSW steps, waits for it,
builds the next POSCAR from the CONTCAR and calls workflow/OxidationStep.py, which
removes product gas, adds O2 when the gas has run low and appends the frames to the
trajectory. Here the VASP job is replaced by Engine.Run and everything after it is
OxidationStep.main, unchanged.

The workspace has SGUSCHI's layout, so SGUSCHI's analysis tools read the output:

    Root/OxParams, Root/CovalentRadii
    Root/xyz_files/<Trajectory>.xyz, RateAnalysis_<Trajectory>.csv
    Root/<Trajectory>/Dir_VolSearch/POSCAR             structure and velocities now
    Root/<Trajectory>/Dir_VolSearch/RateAnalysis.csv   one row per finished segment
    Root/<Trajectory>/Dir_VolSearch/<n>/Segment.npz    frames of segment n
    Root/<Trajectory>/Dir_VolSearch/<n>/POSCAR         what segment n started from

The one seam: OxidationStep reads the finished segment with VaspIO.OutcarParser. While
the controller runs, that function is swapped for one that reads Segment.npz and returns
the same dictionary. It is put back afterwards.

What this loop does not do: volsearch_cont rescales the cell between VASP jobs from the
measured pressure. Here the cell stays as it is in the start structure.

Restart: the state is on disk (POSCAR, RateAnalysis.csv, the step folders), so calling
RunTrajectory again continues. A finished MD segment whose controller call did not
happen is not rerun. If the process is killed inside the controller call, after the
frames went to the xyz file and before RateAnalysis.csv was written, those frames are
appended a second time on restart. The VASP loop has the same gap.
"""

from __future__ import annotations

import csv
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from ase import Atoms

from workflow import OxidationStep as Ox
from workflow import VaspIO as vio

from engines import Adapter
from engines.Engines import Segment

# Values of example/OxParams and example/CovalentRadii.
DefaultOxParams = {"InitO2Count": 10, "GasRatio": 2, "AtomicRadiusTol": 1.50,
                   "O2Tol": 0.5, "OSmoothing": 0.001}
DefaultCovalentRadii = {"Zr": 1.45, "O": 0.66, "C": 0.76}

LogName = "EngineLog.csv"
StopName = "engine_stopped"


@dataclass
class Guard:
    """Sanity check of a segment before it reaches the controller.

    A segment fails when two atoms are closer than CloseFactor times the sum of their
    covalent radii, or when the temperature leaves TemperatureRange (as multiples of the
    thermostat setting). Every Every-th frame and the last frame are looked at. An
    interatomic potential used outside the region it was made for tends to show up this
    way, and its frames should not reach the controller or the trajectory.
    """

    CloseFactor: float = 0.7
    TemperatureRange: Tuple[float, float] = (0.3, 3.0)
    Every: int = 10

    def Check(self, Seg: Segment, CovalentRadii: Dict[str, float]) -> str:
        """Empty string if the segment is fine, otherwise what is wrong and where."""
        Radius = np.array([CovalentRadii[S] for S in Seg.Symbols])
        Limit = self.CloseFactor * (Radius[:, None] + Radius[None, :])
        np.fill_diagonal(Limit, 0.0)
        Structure = Seg.FinalAtoms()
        NFrames = len(Seg.Fractional)
        Low, High = (F * Seg.TargetTemperature for F in self.TemperatureRange)
        for Index in sorted(set(range(self.Every - 1, NFrames, self.Every)) | {NFrames - 1}):
            Temperature = float(Seg.Temperature[Index])
            if not (Low < Temperature < High):
                return f"step {Index + 1}: temperature {Temperature:.0f} K outside {Low:.0f} to {High:.0f} K"
            Structure.set_scaled_positions(Seg.Fractional[Index])
            Distance = Structure.get_all_distances(mic=True)
            Bad = np.argwhere(np.triu(Distance < Limit, k=1))
            if len(Bad):
                I, J = (int(X) for X in Bad[0])
                return (f"step {Index + 1}: {Seg.Symbols[I]}{I} and {Seg.Symbols[J]}{J} are "
                        f"{Distance[I, J]:.2f} Angstrom apart, limit {Limit[I, J]:.2f}")
        return ""


def _WriteKeyValueFile(FilePath: Path, Values: Dict) -> None:
    FilePath.write_text("".join(f"{Key} = {Value}\n" for Key, Value in Values.items()),
                        encoding="utf-8")


def SetUpWorkspace(RootDir, TrajectoryName: str, StartAtoms: Atoms,
                   OxParams: Optional[Dict] = None, CovalentRadii: Optional[Dict] = None,
                   TemperatureK: Optional[float] = None, Seed: Optional[int] = None) -> Path:
    """Make a new trajectory folder in SGUSCHI's layout and return its Dir_VolSearch.

    StartAtoms is the start structure, for example a frame of an AIMD run. Without
    velocities it gets Maxwell-Boltzmann velocities at TemperatureK. OxParams and
    CovalentRadii are written only if RootDir does not have them yet, so several
    trajectories can share one root as in SGUSCHI. InitO2Count in OxParams has to be the
    number of O2 molecules in StartAtoms.
    """
    RootDir = Path(RootDir)
    WorkDir = RootDir / TrajectoryName / "Dir_VolSearch"
    if (WorkDir / "POSCAR").exists():
        raise FileExistsError(f"{WorkDir} already holds a trajectory. "
                              "Call RunTrajectory to continue it.")
    WorkDir.mkdir(parents=True)
    (RootDir / "xyz_files").mkdir(exist_ok=True)
    if not (RootDir / "OxParams").exists():
        _WriteKeyValueFile(RootDir / "OxParams", OxParams or DefaultOxParams)
    if not (RootDir / "CovalentRadii").exists():
        _WriteKeyValueFile(RootDir / "CovalentRadii", CovalentRadii or DefaultCovalentRadii)

    Structure = Adapter.GroupByElement(StartAtoms)
    if not np.any(Structure.get_velocities()):
        if TemperatureK is None:
            raise ValueError("StartAtoms has no velocities and no TemperatureK was given.")
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
        MaxwellBoltzmannDistribution(Structure, temperature_K=TemperatureK,
                                     rng=np.random.RandomState(Seed))
        Stationary(Structure)

    Position, CellDim, Velocity = Adapter.AtomsToTables(Structure)
    vio.WritePoscar(WorkDir, Position, CellDim, Velocity)
    return WorkDir


def NextStep(WorkDir: Path) -> int:
    """Number of the segment that is running or due. Same rule as OxidationStep."""
    RatePath = Path(WorkDir) / "RateAnalysis.csv"
    return len(pd.read_csv(RatePath)) if RatePath.exists() else 1


def ReadCurrentAtoms(WorkDir: Path) -> Atoms:
    """The structure and velocities in Dir_VolSearch/POSCAR as ase.Atoms."""
    PoscarData = vio.ReadPoscar(WorkDir, GiveVelocities=True)
    if len(PoscarData) != 3:
        raise ValueError(f"POSCAR in {WorkDir} does not contain velocities.")
    Position, CellDim, Velocity = PoscarData
    Position = vio.FixElementFormatting(Position)
    Velocity = Velocity.copy()
    Velocity["Element"] = Position["Element"].to_numpy()
    return Adapter.TablesToAtoms(Position, CellDim, Velocity)


def RunSegment(WorkDir: Path, Engine, NSteps: int) -> bool:
    """Run the MD of the next segment and store it. False if it was already there."""
    WorkDir = Path(WorkDir)
    Folder = WorkDir / str(NextStep(WorkDir))
    if (Folder / Segment.FileName).exists():
        return False
    Folder.mkdir(exist_ok=True)
    Structure = ReadCurrentAtoms(WorkDir)
    shutil.copy2(WorkDir / "POSCAR", Folder / "POSCAR")
    Engine.Run(Structure, NSteps).Save(Folder)
    return True


def LoadSegmentAsOutcarData(Folder) -> dict:
    """Stand-in for VaspIO.OutcarParser: read Segment.npz of a step folder."""
    return Adapter.SegmentToOutcarData(Segment.Load(Folder))


def CallController(WorkDir: Path) -> bool:
    """Hand the finished segment to OxidationStep. True if the run is over.

    First the POSCAR in Dir_VolSearch is written from the end of the segment, which is
    what volsearch_cont does with the CONTCAR. Writing it again after an interruption
    gives the same file.
    """
    WorkDir = Path(WorkDir)
    Folder = WorkDir / str(NextStep(WorkDir))
    Position, CellDim, Velocity = Adapter.AtomsToTables(Segment.Load(Folder).FinalAtoms())
    vio.WritePoscar(WorkDir, Position, CellDim, Velocity)

    Original = vio.OutcarParser
    vio.OutcarParser = LoadSegmentAsOutcarData
    try:
        Ox.main(WorkDir)
    except SystemExit:
        pass    # OxidationStep leaves with sys.exit(1) when MaxRuntime is reached
    finally:
        vio.OutcarParser = Original
    return (WorkDir / "volsearch_is_done").exists()


def _Log(WorkDir: Path, Row: Dict) -> None:
    LogPath = WorkDir / LogName
    New = not LogPath.exists()
    with open(LogPath, "a", newline="", encoding="utf-8") as Handle:
        Writer = csv.DictWriter(Handle, fieldnames=list(Row))
        if New:
            Writer.writeheader()
        Writer.writerow(Row)


def RunTrajectory(WorkDir, Engine, StepsPerSegment: int = 80,
                  MaxSegments: Optional[int] = None, MaxHours: Optional[float] = None,
                  Guard: Optional[Guard] = None) -> str:
    """Run segments until something says stop. Returns the reason.

    "done"      OxidationStep wrote volsearch_is_done (MaxRuntime of OxParams reached)
    "segments"  MaxSegments controller calls were made in this call
    "hours"     MaxHours of wall time have passed (checked between segments)
    "guard"     the Guard refused a segment. The reason is in the file engine_stopped. The
                segment stays in its step folder and did not reach the controller or the
                xyz file. The run does not continue until both are dealt with by hand.

    StepsPerSegment is NSW of the AIMD: the number of MD steps between two looks of the
    controller. EngineLog.csv in WorkDir gets one line per segment with the wall time of
    the MD and of the controller.
    """
    WorkDir = Path(WorkDir)
    Start = time.time()
    Done = 0
    while True:
        if (WorkDir / "volsearch_is_done").exists():
            return "done"
        if (WorkDir / StopName).exists():
            return "guard"
        if MaxSegments is not None and Done >= MaxSegments:
            return "segments"
        if MaxHours is not None and time.time() - Start >= MaxHours * 3600.0:
            return "hours"

        Step = NextStep(WorkDir)
        T0 = time.time()
        Ran = RunSegment(WorkDir, Engine, StepsPerSegment)
        T1 = time.time()
        Seg = Segment.Load(WorkDir / str(Step))
        if Guard is not None:
            Radii = {K: float(V) for K, V in vio.ReadKeyValueFile(WorkDir.parents[1] / "CovalentRadii").items()}
            Reason = Guard.Check(Seg, Radii)
            if Reason:
                (WorkDir / StopName).write_text(f"segment {Step}, {Reason}\n", encoding="utf-8")
                return "guard"
        CallController(WorkDir)
        T2 = time.time()
        Done += 1
        _Log(WorkDir, {"Step": Step, "MDSteps": StepsPerSegment if Ran else 0,
                       "Atoms": len(ReadCurrentAtoms(WorkDir)),
                       "MeanTemperatureK": round(float(np.nanmean(Seg.Temperature)), 1),
                       "MDSeconds": round(T1 - T0, 3), "ControllerSeconds": round(T2 - T1, 3)})
