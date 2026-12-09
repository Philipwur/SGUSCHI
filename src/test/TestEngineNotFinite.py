"""A segment whose MD gives numbers that are not finite ends the run with a reason."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.calculators.morse import MorsePotential

from engines import Driver
from engines.Engines import NotFinite, Segment

from TestEnginePipeline import FastController, Invoke, OxParamsText, WriteWorkspace  # noqa: F401


class BreaksAfter(MorsePotential):
    """The toy potential, with forces that are not numbers from a given call on."""

    def __init__(self, GoodCalls, **Kwargs):
        super().__init__(**Kwargs)
        self.GoodCalls, self.Calls = GoodCalls, 0

    def calculate(self, *Args, **Kwargs):
        super().calculate(*Args, **Kwargs)
        self.Calls += 1
        if self.Calls > self.GoodCalls:
            self.results["forces"] = np.full_like(self.results["forces"], np.nan)


def Prepared(tmp_path, monkeypatch, GoodCalls):
    WriteWorkspace(tmp_path, OxParamsText.replace("NSims = 2", "NSims = 1"))
    assert Invoke(monkeypatch, tmp_path, Prepare=True) == 0
    Params = Driver.vio.ReadKeyValueFile(tmp_path / "OxParams")
    Engine = Driver.BuildEngine(Params, 300.0)
    Engine.Calculator = BreaksAfter(GoodCalls, epsilon=2.0, r0=1.2, rho0=6.0, rcut1=1.5, rcut2=2.0)
    return tmp_path / "300_1" / "Dir_VolSearch", Engine


def TestEngineRaisesAtTheFirstStepThatIsNotFinite(tmp_path, monkeypatch):
    Work, Engine = Prepared(tmp_path, monkeypatch, GoodCalls=5)
    with pytest.raises(NotFinite, match="of 20"):
        Engine.Run(Driver.ReadCurrentAtoms(Work), 20)


def TestRunStopsWithAReasonAndStoresNothingOfTheSegment(tmp_path, monkeypatch):
    Work, Engine = Prepared(tmp_path, monkeypatch, GoodCalls=30)     # the second segment breaks
    assert Driver.RunTrajectory(Work, Engine, 20) == "guard"
    assert "segment 2, energies or positions are no longer finite at MD step" in (Work / Driver.StopName).read_text()
    assert (Work / "1" / Segment.FileName).exists() and not (Work / "2" / Segment.FileName).exists()
    assert Driver.NextStep(Work) == 2
    assert Driver.RunTrajectory(Work, Engine, 20) == "guard"
