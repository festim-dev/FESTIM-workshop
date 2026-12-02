"""
CHALLENGE 3 - Boundary conditions
=================================

A 0.5 mm tungsten wall faces a plasma on its left side and a vacuum pump on its right.

  * Left surface: the plasma is being ramped up, so the flux of hydrogen coming in
    grows with time. It is 1e17 * t, in H/m2/s, with the time t in seconds.
  * Right surface: the pump removes hydrogen as soon as it arrives, so the
    concentration there stays at zero.

Your task: write the two boundary conditions. The wall, its two surfaces
(left_surface, right_surface) and the hydrogen species (H) are already written out
in the script below, ready for you to use. The temperature and the settings, which
you have not met yet, are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Hydrogen transport: basic" page of the
Boundary conditions chapter. One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 0.5e-3, 201))

# ---- Materials and subdomains (chapter 2) -------------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 0.5e-3], material=tungsten)
left_surface = F.SurfaceSubdomain1D(id=1, x=0)
right_surface = F.SurfaceSubdomain1D(id=2, x=0.5e-3)
my_model.subdomains = [wall, left_surface, right_surface]

# ---- Species (more on these in chapter 4) -------------------------------
H = F.Species("H")
my_model.species = [H]

# ---- Boundary conditions (this chapter) ---------------------------------
# ------------------------------- YOUR TURN -------------------------------
# Make a list with your two boundary conditions in it.
boundary_conditions = None
# -------------------------------------------------------------------------
my_model.boundary_conditions = boundary_conditions

# ---- The rest of the script (later chapters) ----------------------------
# The temperature and the settings are added for you, then the model is run, plotted
# and checked.
finish_solve_plot_and_check(my_model)
