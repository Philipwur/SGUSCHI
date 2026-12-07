"""Toy system for the engine tests: a small slab with one O2 molecule and a Morse potential.

Not a test module itself. Imported by TestEngineAdapter.py and TestEngineLoop.py.
"""

from __future__ import annotations

from ase import Atoms

# Controller settings of the toy runs. The smoothing is fast and the O2 threshold high,
# so that the controller adds O2 after the first and second segment and then stops
# adding: the smoothed count goes 1, 2, 3 and the threshold is 2.5.
ToyOxParams = {"InitO2Count": 1, "GasRatio": 2, "AtomicRadiusTol": 1.50,
               "O2Tol": 2.5, "OSmoothing": 0.5}


def MakeToyAtoms() -> Atoms:
    """A small slab of 12 Zr and 4 C with one O2 molecule in the gas, order O, Zr, C.

    The cell is 30 x 6.4 x 6.4 Angstrom with the slab normal along x, as in SGUSCHI.
    The slab takes up less than a third of x, so the free gas fraction is 1.
    """
    Symbols, Positions = [], []
    Symbols += ["O", "O"]
    Positions += [[19.0, 3.2, 3.2], [20.2, 3.2, 3.2]]
    for X in (1.6, 4.8, 8.0):
        for Y in (1.6, 4.8):
            for Z in (1.6, 4.8):
                Symbols.append("Zr")
                Positions.append([X, Y, Z])
    for Y in (0.0, 3.2):
        for Z in (0.0, 3.2):
            Symbols.append("C")
            Positions.append([3.2, Y, Z])
    return Atoms(symbols=Symbols, positions=Positions, cell=[30.0, 6.4, 6.4], pbc=True)


def MakeToyCalculator():
    """One Morse potential for every pair, with its minimum at the O2 bond length.

    The cut-off of 2.4 Angstrom is shorter than any distance in the slab, so it keeps O2
    molecules bound and leaves the slab atoms free until something collides. It is a
    stand-in to test the loop, not a description of the material.
    """
    from ase.calculators.morse import MorsePotential
    return MorsePotential(epsilon=2.0, r0=1.2, rho0=6.0, rcut1=1.5, rcut2=2.0)
