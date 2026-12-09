"""Bond lengths for single pairs in CovalentRadii (keys of the form A-B)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from workflow import OxidationAnalysis as An

Radii = {"Zr": 1.45, "O": 0.66, "C": 0.76}
# the table that the driver of October 2025 had built in
Table2025 = dict(Radii, **{"O-O": 1.5, "C-O": 1.7, "C-C": 1.7, "Zr-O": 1.8, "Zr-Zr": 1.9, "Zr-C": 1.9})


def Bonds(Elements, Distance, CovalentRadii, Tol):
    Elements = np.array(Elements)
    Matrix = np.full((len(Elements), len(Elements)), float(Distance))
    return An.BuildBondMatrixFromRadii(Elements, Matrix, CovalentRadii, Tol)


def TestWithoutPairEntriesNothingChanges():
    # C-O: radii give (0.76 + 0.66) * 1.5 = 2.13
    assert Bonds(["C", "O"], 2.12, Radii, 1.5)[0, 1]
    assert not Bonds(["C", "O"], 2.14, Radii, 1.5)[0, 1]


@pytest.mark.parametrize("Pair, Cutoff", [(("O", "O"), 2.625), (("C", "O"), 2.975), (("O", "C"), 2.975),
                                          (("C", "C"), 2.975), (("Zr", "O"), 3.15), (("O", "Zr"), 3.15),
                                          (("Zr", "Zr"), 3.325), (("Zr", "C"), 3.325), (("C", "Zr"), 3.325)])
def TestPairLengthTimesToleranceIsTheCutoff(Pair, Cutoff):
    Below, Above = (Bonds(list(Pair), Cutoff + Shift, Table2025, 1.75) for Shift in (-0.01, 0.01))
    assert Below[0, 1] and Below[1, 0] and not Below[0, 0]
    assert not Above[0, 1] and not Above[1, 0]


def TestPairsWithoutAnEntryUseTheRadii():
    Mixed = dict(Radii, **{"C-O": 1.7})
    assert Bonds(["C", "O"], 2.5, Mixed, 1.5)[0, 1]            # 1.7 * 1.5 = 2.55
    assert not Bonds(["O", "O"], 2.0, Mixed, 1.5)[0, 1]        # radii: 1.32 * 1.5 = 1.98
    assert Bonds(["Zr", "O"], 3.16, Mixed, 1.5)[0, 1]          # radii: 2.11 * 1.5 = 3.165


def TestMalformedPairEntryIsRefused():
    with pytest.raises(ValueError, match="A-B"):
        Bonds(["C", "O"], 2.0, dict(Radii, **{"C-O-O": 1.7}), 1.5)


def TestGasDetectionFollowsThePairLengths():
    """A CO with a second O atom 2.5 Angstrom from the C: a free CO by the radii, not by the wider table."""
    Cell = pd.DataFrame(np.eye(3) * 20.0, columns=["x", "y", "z"])
    Position = pd.DataFrame({"Element": ["C", "O", "O"], "x": [0.5, 0.5 + 1.15 / 20, 0.5 - 2.5 / 20],
                             "y": [0.5] * 3, "z": [0.5] * 3})

    def Molecules(CovalentRadii, Tol):
        Gases = An.FindGases(Position, Cell, CovalentRadii, AtomicRadiusTol=Tol)
        return [] if Gases is None or Gases.empty else sorted(tuple(M) for M in Gases["Molecule"])

    assert Molecules(Radii, 1.5) == [("C", "O")]
    assert Molecules(Table2025, 1.75) == [("C", "O", "O")]
