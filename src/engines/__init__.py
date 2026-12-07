"""Molecular dynamics engines other than VASP for the SGUSCHI oxidation loop.

Adapter  SGUSCHI's tables <-> ase.Atoms, and an MD segment in the form of OutcarParser
Engines  the Segment record and the back ends (ASE now)
Driver   the loop: MD segment, then workflow/OxidationStep

Needs ASE (pip install ase). The VASP workflow does not import this package.
"""
