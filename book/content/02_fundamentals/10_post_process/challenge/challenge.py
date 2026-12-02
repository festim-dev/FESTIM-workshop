"""
CHALLENGE 10 - Post-processing
==============================

In a permeation experiment, hydrogen is pushed into the front of a thin tungsten wall
and a detector counts what comes out of the back. The simulation is ready to run, but
nobody has told it what to measure, so it gives no numbers back.

Your task: ask FESTIM to record two things at every time step

  1. how much hydrogen there is in the whole wall,
  2. the flux of hydrogen leaving through the back surface.

The hydrogen (H), the wall and its two surfaces (front_surface, back_surface) are
already written out in the script below, ready for you to use. Only the settings,
which are the next chapter, are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Derived quantities" page of the Post-processing
chapter. One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 0.2e-3, 201))

# ---- Materials and subdomains (chapter 2) -------------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 0.2e-3], material=tungsten)
front_surface = F.SurfaceSubdomain1D(id=1, x=0)
back_surface = F.SurfaceSubdomain1D(id=2, x=0.2e-3)
my_model.subdomains = [wall, front_surface, back_surface]

# ---- Species (chapter 3) ------------------------------------------------
H = F.Species("H")
my_model.species = [H]

# ---- Boundary conditions (chapter 4) ------------------------------------
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=front_surface, value=1e20, species=H),
    F.FixedConcentrationBC(subdomain=back_surface, value=0, species=H),
]

# ---- Temperature (chapter 6) --------------------------------------------
my_model.temperature = 600

# ---- Exports (this chapter) ---------------------------------------------
# ------------------------------- YOUR TURN -------------------------------
inventory = None

permeation_flux = None
# -------------------------------------------------------------------------
my_model.exports = [inventory, permeation_flux]

# ---- The rest of the script (later chapters) ----------------------------
# The settings are added for you, then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model)
