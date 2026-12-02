"""
CHALLENGE 11 - Settings
=======================

In a permeation experiment, hydrogen is pushed into the front of a thin tungsten wall
and a detector counts what comes out of the back. The experiment lasts 400 seconds and
the detector takes one reading every 5 seconds.

Your task: write the settings so that the simulation follows the experiment - same
duration, and one time step per reading.

The concentrations in this problem are very large numbers, so use these tolerances:
an absolute tolerance of 1e8 and a relative tolerance of 1e-10.

The rest of the script is already written out below - you have met every line of
it in the previous chapters. The settings are the last missing piece.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Settings" page.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import run_plot_and_check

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

# ---- Exports (chapter 10) -----------------------------------------------
# the detector: the flux of hydrogen leaving through the back surface
permeation_flux = F.SurfaceFlux(field=H, surface=back_surface)
my_model.exports = [permeation_flux]

# ---- Settings (this chapter) --------------------------------------------
# ------------------------------- YOUR TURN -------------------------------
my_settings = None
# -------------------------------------------------------------------------
my_model.settings = my_settings

# ---- Run ----------------------------------------------------------------
# The script is now complete. This runs it (my_model.initialise() then my_model.run()),
# plots the result and checks it.
run_plot_and_check(my_model)
