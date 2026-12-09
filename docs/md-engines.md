# MD engines other than VASP

Status: experimental, on branch `MDEngines`. The VASP workflow is unchanged and does not
import this code.

The package `src/engines` runs the oxidation loop with the molecular dynamics of a segment
done by something other than a VASP job. The oxidation controller is the same
`workflow/OxidationStep.py` that `volsearch_cont` calls. Two uses are in mind: cheap test
problems that go through the loop in seconds, and production runs with an interatomic
potential.

## What it does

`volsearch_cont` submits a VASP job of NSW steps, builds the next POSCAR from the CONTCAR
and calls `OxidationStep.py`. `engines/Driver.py` keeps that order:

1. read `Dir_VolSearch/POSCAR` (positions and velocities),
2. run `StepsPerSegment` MD steps with the engine and store them as `<n>/Segment.npz`,
3. write the POSCAR from the end of the segment,
4. call `OxidationStep.main`. During the call `VaspIO.OutcarParser` is swapped for a
   function that returns the stored segment in the same form, and put back afterwards.

The workspace layout is the usual one (`OxParams`, `CovalentRadii`, `xyz_files/`,
`<Trajectory>/Dir_VolSearch/` with `POSCAR`, `RateAnalysis.csv` and numbered step folders),
so the xyz trajectory and `RateAnalysis.csv` come out in the usual formats.

| File | Content |
|---|---|
| `engines/Adapter.py` | Position, cell and velocity tables to and from `ase.Atoms`, a segment as `OutcarParser` output |
| `engines/Engines.py` | `Segment`, `AseEngine` (Nose-Hoover chain, Langevin or no thermostat), `SegmentFromFrames` |
| `engines/Driver.py` | `SetUpWorkspace`, `RunSegment`, `CallController`, `RunTrajectory`, `Guard` |

An engine is any object with `Run(Structure, NSteps) -> Segment`. A LAMMPS back end has to
offer that call and nothing else.

## Use from OxParams

Add the engine keys to `OxParams` and start `SGUSCHI.py` as usual. The workspace needs
`OxParams`, `CovalentRadii` and the `POSCAR` of the solid. No INCAR, KPOINTS, POTCAR,
`job.in` or `jobsub` is read.

```
Engine               = ase
EngineCalculator     = ase.calculators.morse:MorsePotential   # package.module:Callable
EngineCalculatorArgs = {"epsilon": 2.0, "r0": 1.2}            # its keyword arguments, optional
EngineTimeStep       = 1.0          # fs
EngineSteps          = 80           # MD steps between two controller calls
EngineThermostat     = nose-hoover  # or langevin, none
EngineThermostatSteps = 40          # time constant of the thermostat in MD steps
EngineThermostatChain = 3           # thermostat variables of the Nosé-Hoover chain, 1 = single thermostat
EngineGuard          = on           # off skips the sanity check described below
MaxRuntime           = 100          # ps, required: nothing else ends an engine run

# optional
EngineMaxHours        = 3.5         # wall time after which the loop is left between two segments
EngineStartStructures = Starts      # folder with one start structure per trajectory
EngineSeed            = 1           # makes the start velocities repeatable
```

`SGUSCHI.py` then prepares the trajectory folders with the usual vacuum and O2 placement,
draws velocities at the temperature of each folder, and starts `engines/Run.py` per
trajectory where it would start `volsearch_cont`. No job is submitted to a scheduler: the
MD runs inside the process that `SGUSCHI.py` started. Running `SGUSCHI.py` again continues
unfinished trajectories, and raising `MaxRuntime` reopens finished ones, as with VASP.
`SimulationSummary.py` reads the result as it is. Without the `Engine` key nothing changes.

`JobSpecs` and `Relaxation = bulk` are refused together with an engine.

### Wall-time limit

The MD runs inside the cluster job that started `SGUSCHI.py`, so the time limit of that job
ends it. With `EngineMaxHours` each engine loop leaves by itself between two segments once
that wall time has passed, with exit code 3. `SGUSCHI.py` reports the trajectory as paused,
not as failed, and the next call continues it. Set it a little below the time limit of the
job. A job that is killed instead also continues, with the gap described under "Not yet
there".

### Start structures of your own

With `EngineStartStructures` no start structure is built. Each trajectory starts from its
own file in the named folder (relative to the workspace, or absolute). The file of
trajectory `973_2` is the one named `973_2` plus an extension, for example `973_2.vasp` or
`973_2.xyz`, in any format `ase.io.read` recognises from the extension. The structure is
used as it is: it has to contain the gas, with the surface normal along x, and
`InitO2Count` must be the number of O2 molecules in it by the rule of the controller. The
setup checks that and stops before any folder is made if a file is missing or holds another
number. Velocities in the file are kept, otherwise they are drawn. The `POSCAR` of the
solid is not needed. This is the way to repeat runs from the start structures of earlier
runs, for example of an AIMD ensemble.

### Thermostat time constant

`EngineThermostatSteps` is the time constant of the thermostat in MD steps: `tdamp` of ASE
for the Nosé-Hoover chain, the inverse friction for Langevin. It is not the period with
which the temperature swings. VASP with `SMASS = 0` chooses a Nosé mass for a period of 40
steps, and a Nosé-Hoover chain with a time constant of 40 steps swings several times more
slowly than that, so the default couples more loosely than such an AIMD. When an engine run
has to repeat an AIMD, calibrate the value: take the temperature per step inside segments
of both runs and compare the lag of the first minimum of its autocorrelation, which is half
a swing, and the spread of the segment means.

`EngineThermostatChain` is the number of thermostat variables of the Nosé-Hoover chain. The
default of 3 is that of ASE. With 1 the thermostat is a single Nosé-Hoover thermostat, the
kind VASP uses with `SMASS >= 0`.

### Cell update

With `EngineCellUpdate = on` the cell is adjusted after every segment by the rule that
`volsearch_cont` applies in a VASP run. The stress of the calculator is stored at every
step. After a segment its mean is taken, the kinetic pressure N k T / V at the thermostat
temperature is added to the three diagonal terms and the target pressure
`EngineCellPressure` (kbar, `press` of `job.in`) is subtracted. The mean of that pressure
over the last `EngineCellAverage` segments (`navg`), divided by `EngineCellFactor`
(`factor`, in kbar), is the strain: new cell = cell (1 + strain). The atoms keep their
fractional positions and their velocities. The defaults are those of `example/job.in`:
target 0, 3 segments, factor 3000000.

`CellPressureHistory.csv` in the trajectory folder gets one row per segment with the cell
the segment ran in and the six pressure terms (XX YY ZZ XY YZ ZX, kbar, positive when the
cell pushes outwards). `Segment.npz` then also holds `Stress` (frames x 6, eV per cubic
Angstrom, ASE order and sign, without the kinetic part).

A new row is added at the end of the history file, so the file can be read while the run
goes on. If a write is refused because another computer has the file open, which happens
on network shares, it is tried again for five minutes. If a run stops between the
controller call and the cell update of a segment, the update is made when the run is
started again.

Two things differ from the VASP path. There is no Pulay term, because a calculator without
a plane-wave basis has no Pulay stress. And the cell is only as good as the stress of the
calculator: check it against reference stresses before the update is switched on, in
particular for a force field that was fitted on energies and forces alone. The calculator
must offer the stress, otherwise the run stops before it starts.

### Start velocities

Without `EngineSeed` the velocities differ from call to call. With it, each trajectory gets
a seed made from that number and its label, so the same `OxParams` gives the same start
velocities again and no two trajectories share them.

## Use from Python

```python
from ase.calculators.morse import MorsePotential      # any ASE calculator
from engines import Driver
from engines.Engines import AseEngine

Engine = AseEngine(MorsePotential(), TemperatureK=1273, TimeStepFs=1.0, Thermostat="nose-hoover")
WorkDir = Driver.SetUpWorkspace("Root", "Run_1", StartAtoms)      # ase.Atoms, slab normal along x
Driver.RunTrajectory(WorkDir, Engine, StepsPerSegment=80, Guard=Driver.Guard())
```

Calling `RunTrajectory` again on the same `WorkDir` continues the run. `MaxRuntime` (ps) in
`OxParams` ends it through the `volsearch_is_done` file. `InitO2Count` in `OxParams` has to
be the number of O2 molecules in the start structure.

`Guard` is an optional sanity check. A segment is refused when two atoms are closer than
0.7 times the sum of their covalent radii or the temperature leaves 0.3 to 3 times the
thermostat setting. The refused segment stays in its step folder, does not reach the
controller or the xyz file, and `RunTrajectory` returns `"guard"` until the file
`engine_stopped` is removed by hand.

Apart from the `Guard`, a segment is given up at the first MD step whose energy or
positions are not finite numbers. Nothing of that segment is stored, the reason goes to
`engine_stopped` and `RunTrajectory` returns `"guard"` in the same way. This also holds
with `EngineGuard = off`.

## Tests

`TestEngineAdapter.py` (6 tests) and `TestEngineLoop.py` (13 tests) run with the rest of the
suite when ASE is installed and are skipped without it. The loop tests use a toy system of
12 Zr, 4 C and one O2 molecule under one Morse potential (`EngineToySystem.py`): three
segments with the expected O2 additions, continuity between segments, restart, stop on
`MaxRuntime`, the guard.

`TestEnginePipeline.py` (15 tests) sends a toy problem through the whole pipeline:
`SGUSCHI.main` on a workspace with three input files, two trajectories, one engine process
each, three segments through the controller, `MaxRuntime` stop, a second call that finds
everything done, continuation after `MaxRuntime` is raised, `--prepare-only`, refusal
of bad engine settings before anything is written, start structures of your own (used as
they are, refused when missing or with the wrong number of O2), repeatable velocities, and
a pause by `EngineMaxHours` that the next call continues. It takes about 10 s.

`TestEngineRecordedSegments.py` (3 tests) needs a recorded AIMD run and is skipped unless
the environment variable `SGUSCHI_AIMD_ZIP` names the archive `ZrC.zip`. Three step folders
of the run ZrC 1273 K run 2 (456, 493, 500) go through the controller once from the real
OUTCAR and once through the engine path, with the frames read by ASE's OUTCAR reader. The
new row of `RateAnalysis.csv`, the next POSCAR and the 80 frames appended to the xyz file
have to agree, and the decision has to equal the recorded one (O2 added in 456, one CO
removed in 493, nothing in 500).

The toy runs use the Langevin thermostat, which every ASE version has. The two tests of
the Nose-Hoover chain, the default of the engine, are skipped on ASE older than 3.24,
where the class is missing.

Not tested in the suite: runs longer than three segments. Outside the suite, a run of a
116-atom ZrC slab with ten O2 under a MACE model went through several hundred segments on a
GPU node, with one restart (9 December 2026).

## Differences from the VASP loop

- The cell is fixed. `volsearch_cont` rescales it between VASP jobs from the averaged
  pressure.
- The time step is fixed. `AdjustPOTIM` follows the convergence of the electronic loop,
  which a calculator without one does not have.
- Frame i of a segment is the structure after step i + 1, so the last frame is the
  structure the controller sees in the POSCAR. In a VASP OUTCAR the first frame is the
  start structure and the CONTCAR is one step after the last frame.
- The thermostat starts fresh in every segment, as with VASP, because the POSCAR carries
  no thermostat state.

## Not yet there

- No LAMMPS back end.
- `JobSpecs` and bulk relaxation together with an engine.
- A killed engine loop continues from the last finished segment when `SGUSCHI.py` is
  started again. `EngineMaxHours` avoids the kill.
- If the process is killed inside the controller call, after the frames were appended to
  the xyz file and before `RateAnalysis.csv` was written, the frames are appended a second
  time on restart. The VASP loop has the same gap.
