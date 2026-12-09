"""Run one trajectory with the MD engine named in OxParams.

SGUSCHI.py starts this in a Dir_VolSearch in place of volsearch_cont when OxParams has
an Engine other than vasp. It can also be started by hand:

    python /path/to/SGUSCHI/src/engines/Run.py [Dir_VolSearch]

Exit code 0: the run reached MaxRuntime. 2: the sanity check refused a segment (see the
file engine_stopped). 3: EngineMaxHours of wall time have passed and the loop was left
between two segments. 1: anything else. Starting it again continues the trajectory.
"""

import sys
from pathlib import Path

PausedExitCode = 3      # not finished and nothing wrong: start again to continue

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main(Argv=None) -> int:
    from engines import Driver
    from utils.FolderUtils import TrajectoryRoot

    Argv = sys.argv[1:] if Argv is None else Argv
    WorkDir = Path(Argv[0] if Argv else ".").resolve()
    RootDir, Label = TrajectoryRoot(WorkDir)
    Params = Driver.vio.ReadKeyValueFile(RootDir / "OxParams")
    try:
        Engine = Driver.BuildEngine(Params, Driver.TemperatureFromLabel(Label))
    except (ValueError, ImportError, AttributeError) as Error:
        print("ERROR engine settings in {}: {}".format(RootDir / "OxParams", Error))
        return 1
    GuardOn = str(Params.get("EngineGuard", "on")).strip().lower() not in ("off", "false", "0", "no")
    Reason = Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=int(Params.get("EngineSteps", 80)),
                                  MaxHours=Driver.MaxHoursOf(Params),
                                  Guard=Driver.Guard() if GuardOn else None,
                                  CellUpdate=Driver.CellUpdateOf(Params))
    print("Engine loop in {} ended: {}".format(WorkDir, Reason))
    if Reason == "guard":
        print((WorkDir / Driver.StopName).read_text(encoding="utf-8").strip())
    return {"done": 0, "guard": 2, "hours": PausedExitCode}.get(Reason, 1)


if __name__ == "__main__":
    raise SystemExit(main())
