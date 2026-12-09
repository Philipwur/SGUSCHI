"""Molecular dynamics back ends.

An engine does one thing: it takes a structure with velocities, runs a number of MD
steps and returns a Segment. The driver does not care which program ran the steps, so
a LAMMPS back end only has to offer the same Run method.

    Engine.Run(Structure, NSteps) -> Segment

A Segment holds what SGUSCHI reads from the OUTCAR of one VASP job (a frame per step,
energies, temperature) plus the velocities after the last step, which VASP writes to
the CONTCAR.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from ase import Atoms, units


@dataclass
class Segment:
    """One stretch of MD between two calls of the oxidation controller."""

    Symbols: List[str]              # element per atom, grouped by element
    Cell: np.ndarray                # 3 x 3, Angstrom, constant inside the segment
    Fractional: np.ndarray          # frames x atoms x 3, frame i is after step i + 1
    TimeStepFs: float
    TargetTemperature: float        # K, the thermostat setting (TEBEG in VASP)
    FinalVelocities: np.ndarray     # atoms x 3, Angstrom per fs, after the last step
    EPot: Optional[np.ndarray] = None         # eV per frame
    EKin: Optional[np.ndarray] = None         # eV per frame
    Temperature: Optional[np.ndarray] = None  # K per frame
    Stress: Optional[np.ndarray] = None       # frames x 6, eV per cubic Angstrom, ASE order
                                              # (xx yy zz yz xz xy), positive = tensile,
                                              # without the kinetic part. Only when asked for.

    FileName = "Segment.npz"

    def FinalAtoms(self) -> Atoms:
        """The structure after the last step, with velocities."""
        Structure = Atoms(symbols=list(self.Symbols), scaled_positions=self.Fractional[-1],
                          cell=self.Cell, pbc=True)
        Structure.set_velocities(np.asarray(self.FinalVelocities) / units.fs)
        return Structure

    def Save(self, Folder) -> Path:
        """Write Segment.npz into Folder. The file appears only when it is complete."""
        Folder = Path(Folder)
        Folder.mkdir(parents=True, exist_ok=True)
        Temporary = Folder / "Segment.tmp.npz"
        NFrames = len(self.Fractional)

        def Column(Values):
            return np.full(NFrames, np.nan) if Values is None else np.asarray(Values, float)

        np.savez_compressed(
            Temporary,
            Symbols=np.array(list(self.Symbols)),
            Cell=np.asarray(self.Cell, float),
            Fractional=np.asarray(self.Fractional, float),
            TimeStepFs=float(self.TimeStepFs),
            TargetTemperature=float(self.TargetTemperature),
            FinalVelocities=np.asarray(self.FinalVelocities, float),
            EPot=Column(self.EPot), EKin=Column(self.EKin), Temperature=Column(self.Temperature),
            **({} if self.Stress is None else {"Stress": np.asarray(self.Stress, float)}),
        )
        Target = Folder / self.FileName
        os.replace(Temporary, Target)
        return Target

    @classmethod
    def Load(cls, Folder) -> "Segment":
        with np.load(Path(Folder) / cls.FileName) as Data:
            return cls(
                Symbols=[str(S) for S in Data["Symbols"]],
                Cell=Data["Cell"], Fractional=Data["Fractional"],
                TimeStepFs=float(Data["TimeStepFs"]),
                TargetTemperature=float(Data["TargetTemperature"]),
                FinalVelocities=Data["FinalVelocities"],
                EPot=Data["EPot"], EKin=Data["EKin"], Temperature=Data["Temperature"],
                Stress=Data["Stress"] if "Stress" in Data.files else None,
            )


def SegmentFromFrames(Frames: Sequence[Atoms], TimeStepFs: float, TargetTemperature: float,
                      FinalVelocities: Optional[np.ndarray] = None) -> Segment:
    """Build a Segment from a list of ase.Atoms, one per step.

    For trajectories that some other program wrote (a LAMMPS dump, a VASP OUTCAR read
    with ASE). Energies are taken from the frames when they carry a calculator result.
    FinalVelocities in Angstrom per fs, zero if not given.
    """
    if len(Frames) == 0:
        raise ValueError("No frames.")
    Symbols = Frames[0].get_chemical_symbols()

    def Energy(Frame):
        try:
            return float(Frame.get_potential_energy())
        except Exception:
            return np.nan

    if FinalVelocities is None:
        FinalVelocities = np.zeros((len(Symbols), 3))
    return Segment(
        Symbols=Symbols,
        Cell=np.array(Frames[0].cell),
        Fractional=np.array([F.get_scaled_positions(wrap=True) for F in Frames]),
        TimeStepFs=TimeStepFs,
        TargetTemperature=TargetTemperature,
        FinalVelocities=np.asarray(FinalVelocities, float),
        EPot=np.array([Energy(F) for F in Frames]),
    )


class NotFinite(ArithmeticError):
    """The MD of a segment gave an energy or a position that is not a finite number."""


class AseEngine:
    """MD with ASE and any ASE calculator (a classical potential, a machine-learned
    force field, a toy potential in the tests).

    Thermostat
        "nose-hoover"  NoseHooverChainNVT, the closest ASE has to the Nose thermostat
                       of the AIMD. Needs ASE 3.24 or later.
        "langevin"     Langevin, works with older ASE.
        "none"         velocity Verlet, constant energy.
    DampingSteps
        Time constant of the thermostat in MD steps (tdamp of ASE for the Nose-Hoover
        chain, 1 / friction for Langevin). This is not the period with which the
        temperature swings: for the Nose-Hoover chain the period is several times longer.
        VASP with SMASS = 0 sets a period of 40 steps, so the default of 40 here couples
        more loosely than such an AIMD. To repeat an AIMD, set the value so that the
        temperature of the two runs swings alike (see docs/md-engines.md).
    RecordStress
        Store the stress of the calculator at every step in the Segment. The driver asks
        for it when the cell is adjusted between segments (EngineCellUpdate).
    ChainLength
        Number of thermostat variables of the Nose-Hoover chain. 1 is a single Nose-Hoover
        thermostat, which is what VASP uses with SMASS >= 0. 3 is the default of ASE.
    TimeStepFs
        Fixed. With VASP, AdjustPOTIM changes the step between jobs to follow how fast
        the electronic loop converges. A calculator without an electronic loop gains
        nothing from that, so the step only has to be short enough for the integrator.

    A new thermostat is made for every segment. SGUSCHI does the same: the POSCAR that
    starts the next VASP job carries positions and velocities and no thermostat state.
    """

    def __init__(self, Calculator, TemperatureK: float, TimeStepFs: float = 1.0,
                 Thermostat: str = "nose-hoover", DampingSteps: float = 40.0,
                 Seed: Optional[int] = None, ChainLength: int = 3,
                 RecordStress: bool = False):
        if Thermostat not in ("nose-hoover", "langevin", "none"):
            raise ValueError(f"Unknown thermostat {Thermostat!r}.")
        if int(ChainLength) < 1:
            raise ValueError("ChainLength must be 1 or larger.")
        self.ChainLength = int(ChainLength)
        self.RecordStress = bool(RecordStress)
        self.Calculator = Calculator
        self.TemperatureK = float(TemperatureK)
        self.TimeStepFs = float(TimeStepFs)
        self.Thermostat = Thermostat
        self.DampingSteps = float(DampingSteps)
        self.Random = np.random.RandomState(Seed)

    def _Dynamics(self, Structure: Atoms):
        TimeStep = self.TimeStepFs * units.fs
        Damping = self.DampingSteps * TimeStep
        if self.Thermostat == "nose-hoover":
            try:
                from ase.md.nose_hoover_chain import NoseHooverChainNVT
            except ImportError as Error:
                raise ImportError("The Nose-Hoover chain needs ASE 3.24 or later. "
                                  "Use Thermostat='langevin' with this ASE.") from Error
            return NoseHooverChainNVT(Structure, timestep=TimeStep,
                                      temperature_K=self.TemperatureK, tdamp=Damping,
                                      tchain=self.ChainLength)
        if self.Thermostat == "langevin":
            from ase.md.langevin import Langevin
            return Langevin(Structure, TimeStep, temperature_K=self.TemperatureK,
                            friction=1.0 / Damping, rng=self.Random)
        from ase.md.verlet import VelocityVerlet
        return VelocityVerlet(Structure, TimeStep)

    def Run(self, Structure: Atoms, NSteps: int) -> Segment:
        """Run NSteps from Structure (positions and velocities) and return the Segment.

        Structure itself is not changed.
        """
        Work = Structure.copy()
        Work.calc = self.Calculator
        Dynamics = self._Dynamics(Work)

        Fractional = np.empty((NSteps, len(Work), 3))
        EPot, EKin, Temperature = np.empty(NSteps), np.empty(NSteps), np.empty(NSteps)
        Stress = np.empty((NSteps, 6)) if self.RecordStress else None
        for Step in range(NSteps):
            Dynamics.run(1)
            Fractional[Step] = Work.get_scaled_positions(wrap=True)
            EPot[Step] = Work.get_potential_energy()
            EKin[Step] = Work.get_kinetic_energy()
            Temperature[Step] = Work.get_temperature()
            if not (np.isfinite(EPot[Step]) and np.isfinite(EKin[Step]) and np.all(np.isfinite(Fractional[Step]))):
                raise NotFinite(f"MD step {Step + 1} of {NSteps}")
            if Stress is not None:
                Stress[Step] = Work.get_stress(voigt=True, include_ideal_gas=False)

        return Segment(
            Symbols=Work.get_chemical_symbols(),
            Cell=np.array(Work.cell),
            Fractional=Fractional,
            TimeStepFs=self.TimeStepFs,
            TargetTemperature=self.TemperatureK,
            FinalVelocities=Work.get_velocities() * units.fs,
            EPot=EPot, EKin=EKin, Temperature=Temperature, Stress=Stress,
        )
