"""
CHALLENGE 9 - Gas enclosures
============================

A wall full of hydrogen sits next to a small, empty vacuum chamber. Hydrogen leaks out
of the wall into the chamber as H2 gas, so the pressure in the chamber rises. A small
pump is attached to the chamber and slowly removes the gas again.

    chamber volume                          2e-5  m3
    chamber temperature                     600   K
    area of the wall facing the chamber     1e-2  m2
    pumping speed                           1e-8  m3/s

Your task: create the chamber, with its pump.

The gas (H2) and the surface of the wall that faces the chamber (wall_surface) are
already written out in the script below, ready for you to use. The pressure gauge
and the settings, which you have not met yet, are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Filling an enclosure" and "Openings" pages.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblemDiscontinuous()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 1e-3, 100))

# ---- Materials and subdomains (chapter 2) -------------------------------
material = F.Material(D_0=1e-7, E_D=0.2)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 1e-3], material=material)
left_surface = F.SurfaceSubdomain1D(id=1, x=0)
wall_surface = F.SurfaceSubdomain1D(id=2, x=1e-3)  # the side facing the chamber
my_model.subdomains = [wall, left_surface, wall_surface]

# ---- Species (chapter 4) ------------------------------------------------
H = F.Species("H", subdomains=[wall])
my_model.species = [H]

# ---- Initial conditions (chapter 5) -------------------------------------
# the wall starts full of hydrogen
my_model.initial_conditions = [F.InitialConcentration(value=1e21, species=H, volume=wall)]

# ---- Temperature (chapter 6) --------------------------------------------
my_model.temperature = 600

# ---- Gas and enclosure (this chapter) -----------------------------------
H2 = F.GasSpecies(name="H2", initial_pressure=0)

# at the surface two H atoms leave the wall as one H2 molecule (and the reverse)
my_model.boundary_conditions = [
    F.SurfaceReactionBC(
        reactant=[H, H],
        gas_pressure=H2,
        k_r0=1e-26,
        E_kr=0,
        k_d0=1e14,
        E_kd=0,
        subdomain=wall_surface,
    )
]

# ------------------------------- YOUR TURN -------------------------------
chamber = None
# -------------------------------------------------------------------------

my_model.enclosures = [chamber]

# ---- The rest of the script (later chapters) ----------------------------
# The pressure gauge (an export) and the settings are added for you, then the model is
# run, plotted and checked.
finish_solve_plot_and_check(my_model)
