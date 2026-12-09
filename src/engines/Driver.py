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

import ast
import csv
import importlib
import shutil
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ase import Atoms

from workflow import OxidationStep as Ox
from workflow import VaspIO as vio

from engines import Adapter
from engines.Engines import AseEngine, NotFinite, Segment

# Values of example/OxParams and example/CovalentRadii.
DefaultOxParams = {"InitO2Count": 10, "GasRatio": 2, "AtomicRadiusTol": 1.50,
                   "O2Tol": 0.5, "OSmoothing": 0.001}
DefaultCovalentRadii = {"Zr": 1.45, "O": 0.66, "C": 0.76}

LogName = "EngineLog.csv"
CellHistoryName = "CellPressureHistory.csv"
FileWaitSeconds = 300.0     # how long a refused write of the history is tried again
FilePauseSeconds = 2.0
EVPerCubicAngstromInKbar = 1602.1766208
BoltzmannJPerK = 1.380649e-23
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


# ---------------------------------------------------------------------------
# Engine settings in OxParams (read by SGUSCHI.py and engines/Run.py)
#
#   Engine               = ase                        vasp if absent
#   EngineCalculator     = package.module:Callable    makes the ASE calculator
#   EngineCalculatorArgs = {"key": value}             its keyword arguments, optional
#   EngineTimeStep       = 1.0                        fs
#   EngineSteps          = 80                         MD steps between controller calls
#   EngineThermostat     = nose-hoover                or langevin, none
#   EngineThermostatSteps = 40                        time constant of the thermostat in MD steps
#   EngineThermostatChain = 3                         thermostat variables of the Nose-Hoover chain (1 = single)
#   EngineCellUpdate     = off                        on: adjust the cell after each segment, as volsearch_cont does
#   EngineCellPressure   = 0.0                        target pressure in kbar (press of job.in)
#   EngineCellAverage    = 3                          segments the pressure is averaged over (navg of job.in)
#   EngineCellFactor     = 3000000                    kbar, larger is slower (factor of job.in)
#   EngineGuard          = on                         off skips the sanity check
#   EngineMaxHours       = 3.5                        optional: leave the loop between two segments
#                                                     after this wall time, to be started again
#   EngineStartStructures = Starts                    optional: folder with one start structure per
#                                                     trajectory, named <Label>.<extension>
#   EngineSeed           = 1                          optional: makes the start velocities repeatable
#   MaxRuntime           = ...                        ps, required: nothing else ends the run
# ---------------------------------------------------------------------------

EngineNames = ("ase",)


def EngineName(Params: Dict) -> str:
    return str(Params.get("Engine", "vasp")).strip().strip("\"'").lower()


def _CalculatorArgs(Params: Dict) -> Dict:
    Args = ast.literal_eval(str(Params.get("EngineCalculatorArgs", "{}")))
    if not isinstance(Args, dict):
        raise ValueError("EngineCalculatorArgs must be a dictionary, for example {\"epsilon\": 1.0}")
    return Args


def CheckEngineParams(Params: Dict) -> None:
    """Raise ValueError if OxParams does not describe a runnable engine."""
    Name = EngineName(Params)
    if Name not in EngineNames:
        raise ValueError("Engine must be vasp or one of: {}".format(", ".join(EngineNames)))
    Spec = str(Params.get("EngineCalculator", ""))
    if Spec.count(":") != 1 or not all(Part.strip() for Part in Spec.split(":")):
        raise ValueError("EngineCalculator must be given as package.module:Callable")
    try:
        _CalculatorArgs(Params)
    except (SyntaxError, ValueError) as Error:
        raise ValueError("EngineCalculatorArgs cannot be read: {}".format(Error)) from Error
    if str(Params.get("MaxRuntime", "")).strip() == "":
        raise ValueError("An engine run needs MaxRuntime (ps) in OxParams. Nothing else ends it.")
    float(Params["MaxRuntime"])
    float(Params.get("EngineTimeStep", 1.0))
    if int(Params.get("EngineSteps", 80)) < 1:
        raise ValueError("EngineSteps must be at least 1")
    if str(Params.get("EngineThermostat", "nose-hoover")).strip().lower() not in ("nose-hoover", "langevin", "none"):
        raise ValueError("EngineThermostat must be nose-hoover, langevin or none")
    if float(Params.get("EngineThermostatSteps", 40.0)) <= 0:
        raise ValueError("EngineThermostatSteps must be larger than 0")
    if int(float(Params.get("EngineThermostatChain", 3))) < 1:
        raise ValueError("EngineThermostatChain must be 1 or larger")
    CellUpdateOf(Params)
    Hours = MaxHoursOf(Params)
    if Hours is not None and Hours <= 0:
        raise ValueError("EngineMaxHours must be larger than 0")
    if str(Params.get("EngineSeed", "")).strip() != "":
        int(Params["EngineSeed"])


def CellUpdateOf(Params: Dict) -> Optional[Dict]:
    """Settings of the cell update, or None when EngineCellUpdate is not switched on.

    Target in kbar, Average in segments, Factor in kbar: press, navg and factor of the
    job.in of a VASP run.
    """
    Text = str(Params.get("EngineCellUpdate", "off")).strip().lower()
    if Text not in ("on", "off", "true", "false", "yes", "no", "1", "0"):
        raise ValueError("EngineCellUpdate must be on or off")
    if Text in ("off", "false", "no", "0"):
        return None
    Settings = {"Target": float(Params.get("EngineCellPressure", 0.0)),
                "Average": int(float(Params.get("EngineCellAverage", 3))),
                "Factor": float(Params.get("EngineCellFactor", 3000000.0))}
    if Settings["Average"] < 1:
        raise ValueError("EngineCellAverage must be 1 or larger")
    if not np.isfinite(Settings["Factor"]) or Settings["Factor"] == 0:
        raise ValueError("EngineCellFactor must be a number other than 0")
    return Settings


def SegmentPressure(Seg: Segment, TargetKbar: float = 0.0) -> np.ndarray:
    """The pressure that drives the cell update, from one segment. Six numbers in kbar, in
    the order XX YY ZZ XY YZ ZX, positive when the cell pushes outwards.

    Same sum as PressureAvg of the VASP path: the mean stress of all steps, and on the
    three diagonal terms the kinetic pressure N k T / V at the thermostat temperature minus
    the target pressure. A calculator without a plane-wave basis has no Pulay stress, so
    that term of the VASP path has no counterpart here.
    """
    if Seg.Stress is None:
        raise ValueError("The segment holds no stress. The engine must run with RecordStress.")
    Mean = np.asarray(Seg.Stress, float).mean(axis=0)
    if not np.all(np.isfinite(Mean)):
        raise ValueError("The stress of the segment is not finite.")
    Pressure = -EVPerCubicAngstromInKbar * Mean[[0, 1, 2, 5, 3, 4]]
    Volume = abs(float(np.linalg.det(np.asarray(Seg.Cell, float))))
    Kinetic = BoltzmannJPerK * float(Seg.TargetTemperature) * len(Seg.Symbols) / Volume * 1.0e22
    Pressure[:3] += Kinetic - float(TargetKbar)
    return Pressure


def PredictCell(Cell: np.ndarray, Pressures: np.ndarray, Average: int, Factor: float) -> np.ndarray:
    """The cell for the next segment. Same rule as DetermineSize of the VASP path.

    Pressures holds one row per finished segment (XX YY ZZ XY YZ ZX, kbar). The mean of
    the last Average rows, divided by Factor, is the strain: new cell = cell (1 + strain).
    """
    Pressures = np.atleast_2d(np.asarray(Pressures, float))
    XX, YY, ZZ, XY, YZ, ZX = Pressures[-min(int(Average), len(Pressures)):].mean(axis=0) / float(Factor)
    Scale = np.array([[1.0 + XX, XY, ZX], [XY, 1.0 + YY, YZ], [ZX, YZ, 1.0 + ZZ]])
    return np.asarray(Cell, float) @ Scale


def UpdateCell(WorkDir, Seg: Segment, Step: int, Settings: Dict) -> np.ndarray:
    """Adjust the cell of the POSCAR in WorkDir after segment Step and return the new cell.

    The pressure of the segment goes into CellPressureHistory.csv (one row per segment:
    the cell the segment ran in and the six pressure terms). The atoms keep their
    fractional positions and their velocities, as in the VASP path, where the new lattice
    is written into the POSCAR of the next job. Calling it again for the same segment
    gives the same files.
    """
    WorkDir = Path(WorkDir)
    Columns = ["Step"] + ["Cell{}{}".format(I, J) for I in "123" for J in "xyz"] + ["PXX", "PYY", "PZZ", "PXY", "PYZ", "PZX"]
    HistoryPath = WorkDir / CellHistoryName
    Stored = pd.read_csv(HistoryPath, float_precision="round_trip") if HistoryPath.exists() else pd.DataFrame(columns=Columns)
    Kept = Stored[Stored["Step"] < Step]
    Row = [int(Step)] + [float(X) for X in np.asarray(Seg.Cell, float).ravel()] + [float(X) for X in SegmentPressure(Seg, Settings["Target"])]
    NewRow = pd.DataFrame([Row], columns=Columns)
    History = pd.concat([Kept, NewRow], ignore_index=True) if len(Kept) else NewRow.copy()
    History["Step"] = History["Step"].astype(int)
    NewRow["Step"] = NewRow["Step"].astype(int)

    NewCell = PredictCell(Seg.Cell, History[Columns[10:]].to_numpy(float), Settings["Average"], Settings["Factor"])
    if not np.all(np.isfinite(NewCell)) or np.linalg.det(NewCell) <= 0:
        raise ValueError(f"The cell update after segment {Step} gave an unusable cell.")
    Structure = ReadCurrentAtoms(WorkDir)
    Structure.set_cell(NewCell, scale_atoms=True)
    vio.WritePoscar(WorkDir, *Adapter.AtomsToTables(Structure))

    # The row is written after the POSCAR, so a row in the history says that the cell of
    # that segment was adjusted (CatchUpCell relies on it). In the usual case it is added
    # at the end of the file. The file is replaced only when rows had to go, which is the
    # case when a segment is done again.
    if HistoryPath.exists() and len(Kept) == len(Stored):
        def Write():
            with open(HistoryPath, "a", newline="", encoding="utf-8") as Handle:
                NewRow.to_csv(Handle, header=False, index=False)
    else:
        def Write():
            Temporary = WorkDir / (CellHistoryName + ".tmp")
            History.to_csv(Temporary, index=False)
            Temporary.replace(HistoryPath)
    _Patiently(Write)
    return NewCell


def _Patiently(Action):
    """Call Action, and again after a pause for as long as the file system refuses it.

    On a network share a file cannot be replaced, and sometimes not be written, while
    another computer has it open. The refusal ends when that computer lets go. After
    FileWaitSeconds the error is raised.
    """
    End = time.time() + FileWaitSeconds
    while True:
        try:
            return Action()
        except PermissionError:
            if time.time() >= End:
                raise
            time.sleep(FilePauseSeconds)


def CatchUpCell(WorkDir, Settings: Dict) -> bool:
    """Make a cell update that an interruption left out. True if one was made.

    The controller counts a segment before its cell update is made. If the run stopped in
    between, the last counted segment has no row in the history. Its update is then made
    from the stored segment, so the continued run is the run that was not interrupted.
    """
    WorkDir = Path(WorkDir)
    Last = NextStep(WorkDir) - 1
    Folder = WorkDir / str(Last)
    if Last < 1 or (WorkDir / "volsearch_is_done").exists() or not (Folder / Segment.FileName).exists():
        return False
    if (WorkDir / str(Last + 1) / Segment.FileName).exists():
        return False    # the next segment has run already, in the cell as it was
    HistoryPath = WorkDir / CellHistoryName
    if HistoryPath.exists():
        Steps = pd.read_csv(HistoryPath)["Step"]
        if len(Steps) and int(Steps.max()) >= Last:
            return False
    Seg = Segment.Load(Folder)
    if Seg.Stress is None:
        return False    # the segment ran without the cell update
    UpdateCell(WorkDir, Seg, Last, Settings)
    return True


def MaxHoursOf(Params: Dict) -> Optional[float]:
    """EngineMaxHours of OxParams as a number, None if it is not set."""
    Text = str(Params.get("EngineMaxHours", "")).strip()
    return float(Text) if Text else None


def VelocitySeed(Params: Dict, Label: str) -> Optional[int]:
    """Seed for the start velocities of trajectory Label: None without EngineSeed in OxParams.

    Each trajectory gets its own seed, and the same OxParams gives the same velocities again.
    """
    Text = str(Params.get("EngineSeed", "")).strip()
    if not Text:
        return None
    return (int(Text) + zlib.crc32(str(Label).encode("utf-8"))) % (2 ** 32)


def StartStructureFile(RootDir, Params: Dict, Label: str) -> Optional[Path]:
    """The start structure of trajectory Label, None if OxParams has no EngineStartStructures.

    EngineStartStructures names a folder, relative to the workspace or absolute. The file of a
    trajectory is the one whose name without extension is the label, for example 973_2.vasp
    or 973_2.xyz. Any format that ase.io.read recognises from the extension will do.
    """
    Text = str(Params.get("EngineStartStructures", "")).strip().strip("\"'")
    if not Text:
        return None
    Folder = Path(Text) if Path(Text).is_absolute() else Path(RootDir) / Text
    Found = sorted(File for File in Folder.glob(Label + ".*") if File.is_file() and File.stem == Label)
    if len(Found) != 1:
        raise FileNotFoundError("EngineStartStructures: expected one file {}.<extension> in {}, found {}".format(
            Label, Folder, len(Found)))
    return Found[0]


def CountO2(Structure: Atoms, CovalentRadii: Dict[str, float], AtomicRadiusTol: float) -> int:
    """Number of O2 molecules in Structure by the rule of the controller (FindGases)."""
    from workflow import OxidationAnalysis as an
    Position, CellDim, _ = Adapter.AtomsToTables(Adapter.GroupByElement(Structure))
    Gases = an.FindGases(Position, CellDim, CovalentRadii, AtomicRadiusTol=AtomicRadiusTol)
    if Gases is None or Gases.empty:
        return 0
    return int(sum(1 for Molecule in Gases["Molecule"] if tuple(Molecule) == ("O", "O")))


def BuildEngine(Params: Dict, TemperatureK: float):
    """Make the engine that OxParams describes, for a trajectory at TemperatureK."""
    CheckEngineParams(Params)
    ModuleName, CallableName = (Part.strip() for Part in str(Params["EngineCalculator"]).split(":"))
    Calculator = getattr(importlib.import_module(ModuleName), CallableName)(**_CalculatorArgs(Params))
    if CellUpdateOf(Params) is not None and "stress" not in getattr(Calculator, "implemented_properties", ["stress"]):
        raise ValueError("EngineCellUpdate needs a calculator that gives the stress, and this one does not.")
    return AseEngine(Calculator, TemperatureK=TemperatureK,
                     TimeStepFs=float(Params.get("EngineTimeStep", 1.0)),
                     Thermostat=str(Params.get("EngineThermostat", "nose-hoover")).strip().lower(),
                     DampingSteps=float(Params.get("EngineThermostatSteps", 40.0)),
                     ChainLength=int(float(Params.get("EngineThermostatChain", 3))),
                     RecordStress=CellUpdateOf(Params) is not None)


def TemperatureFromLabel(Label: str) -> float:
    """Trajectory folders are named <temperature>_<replica>, as SGUSCHI.py makes them."""
    return float(str(Label).split("_")[0])


def SetUpFromOxParams(RootDir, Params: Dict, Labels: List[str]) -> List[str]:
    """Create the trajectory folders Labels from RootDir/POSCAR. Returns log lines.

    The engine counterpart of preprocessing/WorkSpaceSetup.SetupWorkspace. It uses the
    same PreparePOSCAR (vacuum along x by GasRatio, InitO2Count O2 molecules) and needs
    only OxParams, CovalentRadii and the POSCAR of the solid. Velocities are drawn from
    a Maxwell-Boltzmann distribution at the temperature of the folder, with the seed of
    VelocitySeed.

    With EngineStartStructures in OxParams nothing is built: each trajectory starts from
    its own file (see StartStructureFile), which already holds the gas, and the POSCAR of
    the solid is not needed. Velocities in the file are kept. The file must hold InitO2Count
    O2 molecules by the rule of the controller, because the controller counts from there.
    """
    RootDir = Path(RootDir)
    FromFiles = str(Params.get("EngineStartStructures", "")).strip() != ""
    Needed = ("CovalentRadii",) if FromFiles else ("POSCAR", "CovalentRadii")
    Missing = [Name for Name in Needed if not (RootDir / Name).is_file()]
    if Missing:
        raise FileNotFoundError("Missing required files: {}".format(", ".join(Missing)))
    if FromFiles:
        return _SetUpFromStartStructures(RootDir, Params, Labels)

    from preprocessing import OxidationPreprocessing as opp
    Position, CellDim = vio.ReadPoscar(RootDir)
    Position = vio.FixElementFormatting(Position)
    LogLines = []
    for Label in Labels:
        if (RootDir / Label / "Dir_VolSearch").exists():
            LogLines.append("[{}] already exists - skipped".format(Label))
            continue
        NewPosition, NewCellDim = opp.PreparePOSCAR(
            Position.copy(), CellDim.copy(), GasRatio=float(Params["GasRatio"]),
            InitO2=int(Params["InitO2Count"]))
        SetUpWorkspace(RootDir, Label, Adapter.TablesToAtoms(NewPosition, NewCellDim),
                       TemperatureK=TemperatureFromLabel(Label), Seed=VelocitySeed(Params, Label))
        LogLines.append("[{}] set up successfully".format(Label))
    (RootDir / "xyz_files").mkdir(exist_ok=True)
    return LogLines


def _SetUpFromStartStructures(RootDir: Path, Params: Dict, Labels: List[str]) -> List[str]:
    """SetUpFromOxParams for a workspace whose trajectories start from supplied structures.

    All files are read and checked before the first folder is made, so a missing or unfit
    file leaves the workspace as it was.
    """
    from ase.io import read

    Radii = {K: float(V) for K, V in vio.ReadKeyValueFile(RootDir / "CovalentRadii").items()}
    Expected = int(Params["InitO2Count"])
    LogLines, Starts = [], {}
    for Label in Labels:
        if (RootDir / Label / "Dir_VolSearch").exists():
            LogLines.append("[{}] already exists - skipped".format(Label))
            continue
        File = StartStructureFile(RootDir, Params, Label)
        Structure = read(str(File))
        Structure.set_pbc(True)
        Unknown = sorted(set(Structure.get_chemical_symbols()) - set(Radii))
        if Unknown:
            raise ValueError("{}: no covalent radius for {}".format(File.name, ", ".join(Unknown)))
        Found = CountO2(Structure, Radii, float(Params["AtomicRadiusTol"]))
        if Found != Expected:
            raise ValueError("{} holds {} O2 molecules, InitO2Count is {}".format(File.name, Found, Expected))
        Starts[Label] = (File, Structure)
    for Label, (File, Structure) in Starts.items():
        SetUpWorkspace(RootDir, Label, Structure, TemperatureK=TemperatureFromLabel(Label),
                       Seed=VelocitySeed(Params, Label))
        LogLines.append("[{}] set up from {}".format(Label, File.name))
    (RootDir / "xyz_files").mkdir(exist_ok=True)
    return LogLines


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
                  Guard: Optional[Guard] = None, CellUpdate: Optional[Dict] = None) -> str:
    """Run segments until something says stop. Returns the reason.

    "done"      OxidationStep wrote volsearch_is_done (MaxRuntime of OxParams reached)
    "segments"  MaxSegments controller calls were made in this call
    "hours"     MaxHours of wall time have passed (checked between segments)
    "guard"     the Guard refused a segment, or the MD of a segment gave numbers that are
                no longer finite (then nothing of that segment is stored, with or without
                a Guard). The reason is in the file engine_stopped. The
                segment stays in its step folder and did not reach the controller or the
                xyz file. The run does not continue until both are dealt with by hand.

    StepsPerSegment is NSW of the AIMD: the number of MD steps between two looks of the
    controller. EngineLog.csv in WorkDir gets one line per segment with the wall time of
    the MD and of the controller.

    CellUpdate (the result of CellUpdateOf) switches on the adjustment of the cell after
    each segment. The engine must then have been built with RecordStress.
    """
    WorkDir = Path(WorkDir)
    Start = time.time()
    Done = 0
    if CellUpdate is not None:
        CatchUpCell(WorkDir, CellUpdate)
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
        try:
            Ran = RunSegment(WorkDir, Engine, StepsPerSegment)
        except NotFinite as Error:
            (WorkDir / StopName).write_text(f"segment {Step}, energies or positions are no longer finite at {Error}\n", encoding="utf-8")
            return "guard"
        T1 = time.time()
        Seg = Segment.Load(WorkDir / str(Step))
        if Guard is not None:
            Radii = {K: float(V) for K, V in vio.ReadKeyValueFile(WorkDir.parents[1] / "CovalentRadii").items()}
            Reason = Guard.Check(Seg, Radii)
            if Reason:
                (WorkDir / StopName).write_text(f"segment {Step}, {Reason}\n", encoding="utf-8")
                return "guard"
        Finished = CallController(WorkDir)
        if CellUpdate is not None and not Finished:
            UpdateCell(WorkDir, Seg, Step, CellUpdate)
        T2 = time.time()
        Done += 1
        _Log(WorkDir, {"Step": Step, "MDSteps": StepsPerSegment if Ran else 0,
                       "Atoms": len(ReadCurrentAtoms(WorkDir)),
                       "MeanTemperatureK": round(float(np.nanmean(Seg.Temperature)), 1),
                       "MDSeconds": round(T1 - T0, 3), "ControllerSeconds": round(T2 - T1, 3)})
