"""
CHALLENGE 4 - Species and reactions
===================================

Hydrogen diffuses into a tungsten wall that contains defects. A defect is a trap: a
mobile hydrogen atom can fall into an empty trap and get stuck there, and now and then
a trapped atom escapes again.

    mobile H  +  empty trap   <-->   trapped H

    number of traps          5e25    traps/m3
    trapping rate    k_0     9e-17   m3/s      E_k   0.39  eV
    detrapping rate  p_0     1e13    1/s       E_p   1.2   eV

Your task: add this trap to the model. You need
  1. a species for the trapped hydrogen (it cannot move),
  2. the empty traps, which are simply "all the traps minus the full ones",
  3. the reaction between them.

The mobile hydrogen (mobile_H) and the wall it lives in (wall) are already written
out in the script below, ready for you to use. The temperature and the settings,
which you have not met yet, are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Chemical species" and "Reactions" pages.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 10e-6, 501))

# ---- Materials and subdomains (chapter 2) -------------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 10e-6], material=tungsten)
left_surface = F.SurfaceSubdomain1D(id=1, x=0)
right_surface = F.SurfaceSubdomain1D(id=2, x=10e-6)
my_model.subdomains = [wall, left_surface, right_surface]

# ---- Species and reactions (this chapter) -------------------------------
mobile_H = F.Species("H")
my_model.species = [mobile_H]

# ------------------------------- YOUR TURN -------------------------------
trapped_H = None

empty_traps = None

trapping = None
# -------------------------------------------------------------------------

my_model.species.append(trapped_H)
my_model.reactions = [trapping]

# ---- Boundary conditions (chapter 3) ------------------------------------
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=left_surface, value=1e21, species=mobile_H),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=mobile_H),
]

# ---- The rest of the script (later chapters) ----------------------------
# The temperature and the settings are added for you, then the model is run, plotted
# and checked.
finish_solve_plot_and_check(my_model)
