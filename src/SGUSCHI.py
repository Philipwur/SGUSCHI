"""
SGUSCHI.py — unified workspace setup and simulation orchestration.

Called by OxidationMaster (the user-customised Slurm submission script) on the
compute node. Handles everything from folder creation to running volsearch_cont.

Usage (called by OxidationMaster):
    python /path/to/SGUSCHI/src/SGUSCHI.py [WorkDir] [--dry-run] [--prepare-only]

WorkDir defaults to the current working directory (the simulation workspace).
JobSpecs in its OxParams optionally lists child workspaces; absent or [] keeps
the legacy single-workspace behavior. All specifications share one controller.

Re-run behaviour:
    - Existing folders are retained; unsubmitted first-job INCARs are initialized.
    - Inputs of queued or previously started trajectories are left unchanged.
    - Simulations marked done (volsearch_is_done or job.exit=0) are skipped.
    - New temperatures/NSims added to OxParams are set up on next submission.
    - Extra folders on disk not in OxParams are never touched.
"""

import argparse
import ast
import csv
import io
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from utils import StatusLog
from utils import BulkRelaxation
from utils.InitialVasp import NeedsInitialVaspJob, PrepareInitialVasp
from utils.JobSpecs import (
    CheckScientificInputs, LoadJobSpecs, RecordScientificInputs, INPUT_RECORD, REQUIRED_KEYS,
)

# ---------------------------------------------------------------------------
# Path constants — derived from this file's location (src/SGUSCHI.py)
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent          # .../src/
REPO_ROOT = SRC_DIR.parent                         # repo root
VOLSEARCH_CONT = REPO_ROOT / "src" / "dependencies" / "SLUSCHI_mod" / "volsearch_cont"
SIMULATION_SUMMARY_SCRIPT = REPO_ROOT / "src" / "utils" / "SimulationSummary.py"
WORKSPACE_SETUP_MODULE = REPO_ROOT / "src" / "preprocessing" / "WorkSpaceSetup.py"
ENGINE_RUN_SCRIPT = REPO_ROOT / "src" / "engines" / "Run.py"
ENGINE_PAUSED_EXIT = 3      # engines/Run.py: left the loop after EngineMaxHours, not a failure


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def ParseArgs() -> argparse.Namespace:
    Parser = argparse.ArgumentParser(
        description="SGUSCHI workspace setup and orchestration entry point."
    )
    Parser.add_argument(
        "workdir",
        nargs="?",
        default=".",
        help="Simulation workspace directory (default: current directory)",
    )
    Parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without creating folders or launching jobs",
    )
    Parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare pending bulk-relaxation inputs or MD folders; submit no VASP jobs or launch "
             "volsearch_cont (safe to run on a login node)",
    )
    Parser.add_argument(
        "--relax-only", action="store_true",
        help="Run enabled bulk relaxations and stop before creating oxidation trajectories",
    )
    return Parser.parse_args()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def ReadOxParams(WorkDir: Path) -> dict:
    """Read and validate OxParams from WorkDir. Exits on error."""
    OxParamsPath = WorkDir / "OxParams"
    if not OxParamsPath.exists():
        print("ERROR: OxParams not found in {}".format(WorkDir))
        sys.exit(1)

    # Import VaspIO from the bundled src tree
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    try:
        from workflow import VaspIO as vio
    except ImportError as E:
        print("ERROR: could not import VaspIO: {}".format(E))
        sys.exit(1)

    try:
        Params = vio.ReadKeyValueFile(OxParamsPath, RequiredKeys=REQUIRED_KEYS)
    except Exception as E:
        print("ERROR reading OxParams: {}".format(E))
        sys.exit(1)
    return Params


# ---------------------------------------------------------------------------
# Simulation directory helpers
# ---------------------------------------------------------------------------

def GetSimulationDirs(WorkDir: Path, Params: dict) -> List[Tuple[str, Path]]:
    """Return [(label, Dir_VolSearch_path), ...] from Temperatures × NSims."""
    Temperatures = ast.literal_eval(Params["Temperatures"])
    NSims = int(Params["NSims"])
    Result = []
    for Temp in Temperatures:
        for SimIdx in range(1, NSims + 1):
            Label = "{}_{}".format(Temp, SimIdx)
            VolSearchDir = WorkDir / Label / "Dir_VolSearch"
            Result.append((Label, VolSearchDir))
    return Result


def ClassifySimulations(WorkDir: Path, Params: dict) -> Dict[str, str]:
    """Return {label: state} for every expected simulation.

    States:
        'new'     — Dir_VolSearch does not exist; needs setup + initial VASP job
        'pending' — set up but not yet done (includes failed/killed; will be retried)
        'done'    — volsearch_is_done marker or job.exit=0 present
    """
    States: Dict[str, str] = {}
    for Label, VolSearchDir in GetSimulationDirs(WorkDir, Params):
        if not VolSearchDir.exists():
            States[Label] = "new"
            continue
        if (VolSearchDir / "volsearch_is_done").exists():
            States[Label] = "done"
            continue
        ExitFile = VolSearchDir / "job.exit"
        if ExitFile.exists():
            try:
                RC = int(ExitFile.read_text(encoding="utf-8").strip())
                States[Label] = "done" if RC == 0 else "pending"
            except (ValueError, OSError):
                States[Label] = "pending"
            continue
        States[Label] = "pending"
    return States


# ---------------------------------------------------------------------------
# MaxRuntime resume reconciliation
# ---------------------------------------------------------------------------

def AchievedRuntimePs(VolSearchDir: Path) -> Optional[float]:
    """Return the committed simulated time (ps) from RateAnalysis.csv, or None.

    Reads the final 'Time (fs)' entry — the last cumulative time written by
    OxidationStep — and converts fs → ps. Returns None if the file is missing,
    empty, or the time column cannot be parsed.
    """
    RatePath = VolSearchDir / "RateAnalysis.csv"
    if not RatePath.exists():
        return None
    try:
        with RatePath.open("r", encoding="utf-8-sig", errors="ignore", newline="") as File:
            Rows = list(csv.DictReader(File))
    except OSError:
        return None
    if not Rows:
        return None
    for Key in ("Time (fs)", "Time", "Time_fs"):
        Raw = Rows[-1].get(Key)
        if Raw not in (None, ""):
            try:
                return float(Raw) / 1000.0
            except ValueError:
                return None
    return None


def ReopenTimeCappedSimulations(
    WorkDir: Path, Params: dict, DryRun: bool = False
) -> List[str]:
    """Re-enable simulations that stopped at MaxRuntime but sit below a raised cap.

    A run stopped by the runtime cap carries both ``volsearch_is_done`` and
    ``maxruntime_reached``. If OxParams now specifies a ``MaxRuntime`` greater
    than that trajectory's achieved runtime, both markers are removed so the sim
    is reclassified as pending and ``volsearch_cont`` continues it — automating
    the manual "raise MaxRuntime, delete the two markers, resubmit" recovery.

    Natural-convergence stops (``volsearch_is_done`` without ``maxruntime_reached``)
    are never touched. With ``DryRun`` the markers are reported but not deleted.
    Returns the labels that were (or would be) reopened.
    """
    Raw = Params.get("MaxRuntime")
    if Raw is None or str(Raw).strip() == "":
        return []                       # no cap set → leave the manual path alone
    try:
        MaxRuntimePs = float(str(Raw).strip())
    except (TypeError, ValueError):
        print("WARNING: MaxRuntime in OxParams is not a number ({!r}); "
              "skipping time-cap resume check.".format(Raw))
        return []

    Reopened: List[str] = []
    Notes: List[str] = []
    for Label, VolSearchDir in GetSimulationDirs(WorkDir, Params):
        if not (VolSearchDir / "maxruntime_reached").exists():
            continue                    # not a time-cap stop (or never ran)
        Achieved = AchievedRuntimePs(VolSearchDir)
        if Achieved is None:
            Notes.append(
                "  [{}] maxruntime_reached present but runtime unreadable — "
                "left as done (delete markers by hand to force resume).".format(Label))
            continue
        if Achieved < MaxRuntimePs:
            if not DryRun:
                (VolSearchDir / "volsearch_is_done").unlink(missing_ok=True)
                (VolSearchDir / "maxruntime_reached").unlink(missing_ok=True)
            Reopened.append(Label)
            Notes.append(
                "  [{}] runtime {:.3f} ps < MaxRuntime {:.3f} ps — {} time-cap "
                "markers; will continue.".format(
                    Label, Achieved, MaxRuntimePs,
                    "would clear" if DryRun else "cleared"))

    if Notes:
        print("Time-cap resume check (MaxRuntime = {:.3f} ps):".format(MaxRuntimePs))
        for Note in Notes:
            print(Note)
    return Reopened


# ---------------------------------------------------------------------------
# Scheduler command
# ---------------------------------------------------------------------------

def ReadSchedulerCmd(JobInDir: Path) -> List[str]:
    """Return vaspcmd from JobInDir/job.in as a tokenised argv list.

    Falls back to ['sbatch'] if job.in is absent or vaspcmd is not set.
    Example: vaspcmd = sbatch --parsable  →  returns ['sbatch', '--parsable']
    """
    JobInPath = JobInDir / "job.in"
    if not JobInPath.exists():
        return ["sbatch"]
    try:
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
        from workflow import VaspIO as vio
        Params = vio.ReadKeyValueFile(JobInPath)
        RawCmd = Params.get("vaspcmd", "").strip()
        if RawCmd:
            return shlex.split(RawCmd)
    except Exception:
        pass
    return ["sbatch"]


# ---------------------------------------------------------------------------
# Workspace setup
# ---------------------------------------------------------------------------

def RunSetup(WorkDir: Path, Params: dict, NewLabels: List[str], JobNamePrefix: str = "") -> None:
    """Create simulation folders for NewLabels by calling SetupWorkspace."""
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    PreprocessingDir = str(SRC_DIR / "preprocessing")
    if PreprocessingDir not in sys.path:
        sys.path.insert(0, PreprocessingDir)

    try:
        from WorkSpaceSetup import SetupWorkspace
    except ImportError as E:
        print("ERROR: could not import SetupWorkspace: {}".format(E))
        sys.exit(1)

    Temperatures = ast.literal_eval(Params["Temperatures"])
    NSims = int(Params["NSims"])

    # Build (Temp, SimIdx) pairs that correspond to NewLabels
    OnlySimIndices: List[Tuple[int, int]] = []
    for Temp in Temperatures:
        for SimIdx in range(1, NSims + 1):
            Label = "{}_{}".format(Temp, SimIdx)
            if Label in NewLabels:
                OnlySimIndices.append((Temp, SimIdx))

    print("Setting up {} new simulation folder(s)...".format(len(OnlySimIndices)))
    try:
        LogLines = SetupWorkspace(
            WorkDir, Params, OnlySimIndices=OnlySimIndices, JobNamePrefix=JobNamePrefix,
        )
    except Exception as E:
        print("ERROR during workspace setup: {}".format(E))
        sys.exit(1)

    for Line in LogLines:
        print("  " + Line)


# ---------------------------------------------------------------------------
# MD engines other than VASP (optional, see docs/md-engines.md)
# ---------------------------------------------------------------------------

def EngineOf(Params: dict) -> str:
    """Return the MD engine named in OxParams: 'vasp' unless Engine says otherwise."""
    return str(Params.get("Engine", "vasp")).strip().strip("\"'").lower()


def CheckEngineSpec(Spec) -> None:
    """Raise ValueError if a specification asks for an engine run that cannot be made."""
    if Spec.Id:
        raise ValueError("JobSpecs are not supported with Engine = {}".format(EngineOf(Spec.Params)))
    if BulkRelaxation.Enabled(Spec.Params):
        raise ValueError("Relaxation = bulk runs VASP and is not supported with Engine = {}".format(
            EngineOf(Spec.Params)))
    try:
        from engines import Driver
    except ImportError as Error:
        raise ValueError("Engine = {} needs ASE ({})".format(EngineOf(Spec.Params), Error)) from Error
    Driver.CheckEngineParams(Spec.Params)


def RunEngineSetup(WorkDir: Path, Params: dict, NewLabels: List[str]) -> None:
    """Create simulation folders for NewLabels without VASP inputs."""
    from engines import Driver

    print("Setting up {} new simulation folder(s) for engine {}...".format(
        len(NewLabels), EngineOf(Params)))
    try:
        LogLines = Driver.SetUpFromOxParams(WorkDir, Params, NewLabels)
    except Exception as E:
        print("ERROR during workspace setup: {}".format(E))
        sys.exit(1)
    for Line in LogLines:
        print("  " + Line)


def LoopCommand(Vsd: Path) -> Tuple[List[str], str]:
    """Return the command that runs the segment loop in Vsd, and its name for messages."""
    from workflow import VaspIO as vio

    try:
        Engine = EngineOf(vio.ReadKeyValueFile(Vsd.parents[1] / "OxParams"))
    except (OSError, ValueError):
        Engine = "vasp"
    if Engine == "vasp":
        return [str(VOLSEARCH_CONT)], "volsearch_cont"
    return [sys.executable, str(ENGINE_RUN_SCRIPT)], "engine loop ({})".format(Engine)


# ---------------------------------------------------------------------------
# Initial VASP job submission
# ---------------------------------------------------------------------------

def SubmitInitialVaspJobs(
    WorkDir: Path, Params: dict, NewLabels: List[str], LabelPrefix: str = "",
) -> Set[str]:
    """Submit the initial VASP job in each eligible Dir_VolSearch that needs it.

    Returns failed labels qualified by LabelPrefix. Failed dirs are marked with
    job.exit=-1 so the caller can exclude them from volsearch_cont launch and
    avoid waiting on a job that was never queued.
    """
    Failed: Set[str] = set()
    for Label, VolSearchDir in GetSimulationDirs(WorkDir, Params):
        if Label not in NewLabels:
            continue
        Label = "{}/{}".format(LabelPrefix, Label) if LabelPrefix else Label
        if not VolSearchDir.exists():
            continue
        if not NeedsInitialVaspJob(VolSearchDir):
            print("  [{}] initial VASP job already submitted or done — skipped".format(Label))
            continue
        VaspCmd = ReadSchedulerCmd(VolSearchDir)
        Argv = VaspCmd + ["jobsub"]
        Display = " ".join(VaspCmd)
        SubmissionMarker = VolSearchDir / ".vasp_submitted_step"
        try:
            # Match volsearch_cont's queue guard. If interrupted during submission,
            # wait for the possibly accepted job instead of duplicating it.
            # Unlike advisory status markers, failure to persist this guard must
            # prevent submission, otherwise a restart could enqueue a duplicate.
            SubmissionMarker.write_text("1", encoding="utf-8")
            Result = subprocess.run(
                Argv,
                cwd=str(VolSearchDir),
                capture_output=True,
                text=True,
                check=False,
            )
            print("  [{}] {} jobsub → exit {}".format(Label, Display, Result.returncode))
            if Result.stdout.strip():
                print("  [{}]   {}".format(Label, Result.stdout.strip()))
            if Result.returncode != 0:
                if "socket timed out" not in (Result.stdout + Result.stderr).lower():
                    SubmissionMarker.unlink(missing_ok=True)
                if Result.stderr.strip():
                    print("  [{}]   stderr: {}".format(Label, Result.stderr.strip()))
                WriteMarker(VolSearchDir / "job.exit", "-1")
                StatusLog.Append(VolSearchDir, "SGUSCHI", "exit", "-1")
                Failed.add(Label)
            else:
                # Initial step is step 1; log its job ID so the in-flight step is
                # liveness-trackable before volsearch_cont's first poll.
                JobId = ParseJobId(Result.stdout)
                if JobId:
                    StatusLog.Append(VolSearchDir, "SGUSCHI", "submitted", "1 {}".format(JobId))
        except FileNotFoundError:
            SubmissionMarker.unlink(missing_ok=True)
            print("  [{}] ERROR: '{}' not on PATH — initial VASP submission failed".format(
                Label, VaspCmd[0]))
            WriteMarker(VolSearchDir / "job.exit", "-1")
            StatusLog.Append(VolSearchDir, "SGUSCHI", "exit", "-1")
            Failed.add(Label)
        except Exception as E:
            print("  [{}] ERROR: initial VASP submission failed: {!r}".format(Label, E))
            WriteMarker(VolSearchDir / "job.exit", "-1")
            StatusLog.Append(VolSearchDir, "SGUSCHI", "exit", "-1")
            Failed.add(Label)
    return Failed


# ---------------------------------------------------------------------------
# Job markers
# ---------------------------------------------------------------------------

def WriteMarker(MarkerPath: Path, Content: str = "") -> None:
    """Write a marker file atomically (write to .tmp then rename)."""
    TmpPath = MarkerPath.with_suffix(".tmp")
    try:
        MarkerPath.parent.mkdir(parents=True, exist_ok=True)
        TmpPath.write_text(Content, encoding="utf-8")
        TmpPath.replace(MarkerPath)
    except OSError:
        pass


def ParseJobId(Text: str) -> Optional[str]:
    """
    Extract a scheduler job ID from submission output (Slurm or PBS).
    Slurm `sbatch` prints 'Submitted batch job 12345'; PBS `qsub` prints
    '12345.head' or '12345'. Returns None if no ID is found.
    """
    Match = re.search(r"Submitted batch job (\d+)", Text or "")
    if Match:
        return Match.group(1)
    for Token in (Text or "").split():
        Lead = Token.split(".", 1)[0]
        if Lead.isdigit():
            return Lead
    return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _MakeSigtermHandler(Procs: Dict[str, Tuple[subprocess.Popen, Path]]):
    """Return a SIGTERM handler that cleans up all running volsearch_cont processes."""
    def Handler(SigNum, Frame):
        print("\nSGUSCHI: received SIGTERM — stopping all simulations")
        for Label, (Proc, Vsd) in Procs.items():
            if Proc.poll() is None:
                Proc.terminate()
                StatusLog.Append(Vsd, "SGUSCHI", "killed",
                                 "SIGTERM at {}".format(datetime.now().isoformat(timespec="seconds")))
                print("  [{}] terminated + killed event written".format(Label))
            else:
                RC = Proc.returncode
                WriteMarker(Vsd / "job.exit", str(RC))
                StatusLog.Append(Vsd, "SGUSCHI", "exit", str(RC))
        sys.exit(1)
    return Handler


def RunOrchestration(WorkDir: Path, Params: dict, PendingDirs: List[Tuple[str, Path]]) -> int:
    """
    Launch volsearch_cont in parallel for all pending simulation dirs.

    Runs on the compute node. Blocks until all processes finish.
    Appends started/exit/killed events to each Dir_VolSearch's sim_log.tsv (via
    StatusLog) and keeps the job.exit marker that ClassifySimulations reads.
    """
    Commands = {Label: LoopCommand(Vsd) for Label, Vsd in PendingDirs}

    # Validate binary (only when a VASP trajectory is among the pending ones)
    if any(Name == "volsearch_cont" for _, Name in Commands.values()):
        if not VOLSEARCH_CONT.exists():
            print("ERROR: volsearch_cont not found at {}".format(VOLSEARCH_CONT))
            print("Run 'make' in src/dependencies/SLUSCHI_mod/ first.")
            return 1
        if not os.access(str(VOLSEARCH_CONT), os.X_OK):
            print("ERROR: volsearch_cont is not executable.")
            print("Run: chmod +x {}".format(VOLSEARCH_CONT))
            return 1

    Procs: Dict[str, Tuple[subprocess.Popen, Path]] = {}
    LaunchFailures = 0

    # Tell the bundled volsearch_cont (and its csh helpers) where to find
    # sluschipath, so the flow is self-contained and does not rely on
    # ~/.sluschi.rc pointing at the in-repo SLUSCHI_mod directory.
    Env = os.environ.copy()
    Env["sguschipath"] = str(VOLSEARCH_CONT.parent)

    for Label, Vsd in PendingDirs:
        # Clear stale terminal/wait markers from a previous attempt so
        # SimulationSummary doesn't report the restarted sim as FAILED or AWAITING
        # before volsearch_cont rewrites them at exit. (volsearch_cont also removes
        # these at startup; clearing them here closes the brief window before that
        # and keeps the restart cleanup consistent.) The append-only sim_log.tsv is
        # not cleared — the 'started' event below delineates this run from any prior
        # one, so stale terminal events never mask a restart.
        for Stale in ("job.exit", "sguschi_failed", "awaiting_manual_submission"):
            (Vsd / Stale).unlink(missing_ok=True)
        StatusLog.Append(Vsd, "SGUSCHI", "started", datetime.now().isoformat(timespec="seconds"))
        LogPath = Vsd.parent / "log.out"
        Command, LoopName = Commands[Label]
        try:
            with open(str(LogPath), "a", encoding="utf-8") as LogFile:
                Proc = subprocess.Popen(
                    Command,
                    cwd=str(Vsd),
                    stdout=LogFile,
                    stderr=subprocess.STDOUT,
                    env=Env,
                )
            Procs[Label] = (Proc, Vsd)
            print("  [{}] {} started (pid {})".format(Label, LoopName, Proc.pid))
        except OSError as E:
            print("  [{}] ERROR launching {}: {}".format(Label, LoopName, E))
            WriteMarker(Vsd / "job.exit", "-1")
            StatusLog.Append(Vsd, "SGUSCHI", "exit", "-1")
            LaunchFailures += 1

    if not Procs:
        print("No volsearch_cont processes started.")
        return 1

    # Register SIGTERM handler so markers are written on walltime kill
    signal.signal(signal.SIGTERM, _MakeSigtermHandler(Procs))

    # Start SimulationSummary daemon
    if SIMULATION_SUMMARY_SCRIPT.exists():
        try:
            subprocess.Popen(
                [
                    sys.executable,
                    str(SIMULATION_SUMMARY_SCRIPT),
                    str(WorkDir),
                    "--watch-daemon",
                    "--interval", "60",
                    "--oxparams", str(WorkDir / "OxParams"),
                    "--quiet",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass  # daemon is optional; don't abort if it fails

    # Check local child processes only; no scheduler queries or file scans.
    AllPassed = LaunchFailures == 0
    while Procs:
        for Label, (Proc, Vsd) in list(Procs.items()):
            RC = Proc.poll()
            if RC is None:
                continue
            WriteMarker(Vsd / "job.exit", str(RC))
            StatusLog.Append(Vsd, "SGUSCHI", "exit", str(RC))
            Paused = RC == ENGINE_PAUSED_EXIT and Commands[Label][1].startswith("engine loop")
            Status = "OK" if RC == 0 else "FAILED (exit {})".format(RC)
            if Paused:
                Status = "paused after EngineMaxHours, start SGUSCHI.py again to continue"
            print("  [{}] {} finished — {}".format(Label, Commands[Label][1], Status))
            if RC != 0 and not Paused:
                AllPassed = False
            del Procs[Label]
        if Procs:
            time.sleep(30)

    return 0 if AllPassed else 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def WriteExpectedSimulations(
    WorkDir: Path, Simulations: List[Tuple[str, Path]], Grouped: bool = False,
) -> None:
    """Give the summary the controller's IDs and exact paths, including new runs."""
    Buffer = io.StringIO()
    Writer = csv.writer(Buffer, delimiter="\t", lineterminator="\n")
    Writer.writerow(["Simulation", "WorkDir"] + (["JobSpec"] if Grouped else []))
    for Label, Vsd in Simulations:
        Row = [Label, Vsd.relative_to(WorkDir).as_posix()]
        Writer.writerow(Row + ([Label.split("/", 1)[0]] if Grouped else []))
    Expected = WorkDir / ".simulation_summary" / "expected.tsv"
    Expected.parent.mkdir(parents=True, exist_ok=True)
    Temporary = Expected.with_suffix(".tsv.tmp")
    Temporary.write_text(Buffer.getvalue(), encoding="utf-8")
    Temporary.replace(Expected)


def main() -> int:
    # Ensure non-ASCII status characters (em-dashes, arrows) survive on shells
    # whose default encoding is not UTF-8 (notably Windows PowerShell, cp1252).
    for Stream in (sys.stdout, sys.stderr):
        if hasattr(Stream, "reconfigure"):
            try:
                Stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    Args = ParseArgs()
    WorkDir = Path(Args.workdir).resolve()

    if not WorkDir.exists():
        print("ERROR: WorkDir does not exist: {}".format(WorkDir))
        return 1

    print("SGUSCHI — workspace: {}".format(WorkDir))

    # Resolve and validate every spec before changing markers, preparing folders,
    # or submitting any jobs. A missing/bad later spec must not launch earlier ones.
    try:
        Specs = LoadJobSpecs(WorkDir)
        InputRecords = {
            Spec.Id: CheckScientificInputs(Spec) for Spec in Specs
            if Spec.Id or (Spec.Root / INPUT_RECORD).exists()
        }
    except (OSError, ValueError, SyntaxError, TypeError) as Error:
        print("ERROR: {}".format(Error))
        return 1

    # An engine other than VASP is validated before anything is prepared.
    for Spec in Specs:
        if EngineOf(Spec.Params) != "vasp":
            try:
                CheckEngineSpec(Spec)
            except (ValueError, SyntaxError, TypeError) as Error:
                print("ERROR: {}".format(Error))
                return 1
    EngineLabels = {
        Spec.RunId(Label) for Spec in Specs if EngineOf(Spec.Params) != "vasp"
        for Label, _ in GetSimulationDirs(Spec.Root, Spec.Params)
    }

    # Relaxation belongs to the specification, before oxygen or replica setup.
    # Advance preflights every specification before preparing/submitting any.
    try:
        Specs, RelaxFailed = BulkRelaxation.Advance(Specs, Args)
        if getattr(Args, "relax_only", False) or not Specs:
            return 1 if RelaxFailed else 0
        InputRecords = {
            Spec.Id: CheckScientificInputs(Spec) for Spec in Specs
            if Spec.Id or BulkRelaxation.Enabled(Spec.Params) or (Spec.Root / INPUT_RECORD).exists()
        }
    except (OSError, ValueError, SyntaxError, TypeError) as Error:
        print("ERROR bulk relaxation: {}".format(Error))
        return 1

    States: Dict[str, str] = {}
    AllDirs: List[Tuple[str, Path]] = []
    LocalStates = {}
    for Spec in Specs:
        if Spec.Id:
            print("JobSpec {} — {}".format(Spec.Id, Spec.Root))
        Reopened = ReopenTimeCappedSimulations(
            Spec.Root, Spec.Params, DryRun=Args.dry_run or Args.prepare_only,
        )
        SpecStates = ClassifySimulations(Spec.Root, Spec.Params)
        # A dry run must show the same pending plan without deleting markers.
        for Label in Reopened:
            SpecStates[Label] = "pending"
        LocalStates[Spec.Id] = SpecStates
        States.update((Spec.RunId(Label), State) for Label, State in SpecStates.items())
        AllDirs.extend(
            (Spec.RunId(Label), Vsd) for Label, Vsd in GetSimulationDirs(Spec.Root, Spec.Params)
        )

    NewLabels = [L for L, S in States.items() if S == "new"]
    PendingLabels = [L for L, S in States.items() if S in ("new", "pending")]
    DoneLabels = [L for L, S in States.items() if S == "done"]

    print("Simulations: {} new, {} pending, {} done".format(
        len(NewLabels), len(PendingLabels) - len(NewLabels), len(DoneLabels)))

    if Args.dry_run:
        if NewLabels:
            print("Would create folders: {}".format(", ".join(NewLabels)))
        PendingDirsDry = [
            (L, Vsd) for L, Vsd in AllDirs
            if L in PendingLabels
        ]
        if PendingDirsDry:
            print("Would start volsearch_cont in: {}".format(
                ", ".join(L for L, _ in PendingDirsDry)))
        return 0

    # Prepare all specs before submitting any jobs. Keep all process launches in
    # one orchestration call so different specifications run concurrently.
    try:
        for Spec in Specs:
            if Spec.Id or BulkRelaxation.Enabled(Spec.Params):
                RecordScientificInputs(Spec, InputRecords[Spec.Id])
            NewLocal = [L for L, S in LocalStates[Spec.Id].items() if S == "new"]
            if NewLocal and EngineOf(Spec.Params) != "vasp":
                RunEngineSetup(Spec.Root, Spec.Params, NewLocal)
            elif NewLocal:
                RunSetup(Spec.Root, Spec.Params, NewLocal, JobNamePrefix=Spec.Id)
        # Complete preparation for every spec before queuing any first job. This
        # also upgrades old --prepare-only folders, while preserving live runs.
        for Label, Vsd in AllDirs:
            if Label in PendingLabels and Label not in EngineLabels:
                PrepareInitialVasp(Vsd)
        WriteExpectedSimulations(WorkDir, AllDirs, Grouped=bool(Specs[0].Id))
    except (OSError, ValueError) as Error:
        print("ERROR preparing workspaces: {}".format(Error))
        return 1

    if Args.prepare_only:
        if NewLabels:
            print("Prepared {} new simulation folder(s).".format(len(NewLabels)))
        else:
            print("No new simulation folders; checked unsubmitted first-job inputs.")
        print("--prepare-only: skipping VASP job submission and volsearch_cont launch.")
        return 1 if RelaxFailed else 0

    FailedLabels: Set[str] = set()
    for Spec in Specs:
        if EngineOf(Spec.Params) != "vasp":
            continue    # no VASP job to submit: the engine loop does the MD itself
        Eligible = [L for L, S in LocalStates[Spec.Id].items() if S in ("new", "pending")]
        FailedLabels.update(SubmitInitialVaspJobs(
            Spec.Root, Spec.Params, Eligible, LabelPrefix=Spec.Id,
        ))
    if FailedLabels:
        print("Initial VASP submission failed in: {}".format(", ".join(sorted(FailedLabels))))
        print("  → these directories will NOT run volsearch_cont this session.")

    # Collect pending dirs (after setup, new folders are now on disk).
    # Exclude any label whose initial VASP submission failed — otherwise
    # volsearch_cont would sit polling an OUTCAR that never arrives.
    PendingDirs = [
        (L, Vsd) for L, Vsd in AllDirs
        if L in PendingLabels and L not in FailedLabels
    ]

    if not PendingDirs:
        if FailedLabels:
            print("All eligible simulations failed initial submission. Aborting.")
            return 1
        print("All simulations are already done. Nothing to run.")
        return 1 if RelaxFailed else 0

    print("Starting {} for {} simulation(s)...".format(
        "the segment loop" if EngineLabels else "volsearch_cont", len(PendingDirs)))
    RC = RunOrchestration(WorkDir, {}, PendingDirs)
    # Treat the overall run as failed if any initial submission also failed.
    return 1 if (RC != 0 or FailedLabels or RelaxFailed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
