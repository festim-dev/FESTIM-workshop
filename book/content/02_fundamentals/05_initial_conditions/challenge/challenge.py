"""
CHALLENGE 5 - Initial conditions
================================

A 1 mm tungsten wall has been sitting in gas and is now put under vacuum, so
everything inside it slowly leaks out through both surfaces. At the start:

  * Hydrogen is spread evenly through the wall: 2e22 H/m3 everywhere.
  * Deuterium only came in from the right. There is none at the left surface (x = 0),
    1e22 D/m3 at the right surface (x = 1e-3 m), and a straight line in between.

Your task: write the two initial conditions. The wall and the two species (H and D)
are already written out in the script below, ready for you to use. The temperature
and the settings, which you have not met yet, are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Concentration" page of the Initial conditions
chapter. One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 1e-3, 401))

# ---- Materials and subdomains (chapter 2) -------------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 1e-3], material=tungsten)
left_surface = F.SurfaceSubdomain1D(id=1, x=0)
right_surface = F.SurfaceSubdomain1D(id=2, x=1e-3)
my_model.subdomains = [wall, left_surface, right_surface]

# ---- Species (chapter 4) ------------------------------------------------
H = F.Species("H")
D = F.Species("D")
my_model.species = [H, D]

# ---- Boundary conditions (chapter 3) ------------------------------------
# both surfaces face a vacuum, so both gases leak out of both sides
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=left_surface, value=0, species=H),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=H),
    F.FixedConcentrationBC(subdomain=left_surface, value=0, species=D),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=D),
]

# ---- Initial conditions (this chapter) ----------------------------------
# ------------------------------- YOUR TURN -------------------------------
# Make a list with your two initial conditions in it.
initial_conditions = None
# -------------------------------------------------------------------------
my_model.initial_conditions = initial_conditions

# ---- The rest of the script (later chapters) ----------------------------
# The temperature and the settings are added for you, then the model is run, plotted
# and checked.
finish_solve_plot_and_check(my_model)
