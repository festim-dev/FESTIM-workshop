"""
SOLUTION 10 - Post-processing
=============================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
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
# "Total" adds up the hydrogen over the whole volume ("Average" would divide by its size).
inventory = F.TotalVolume(field=H, volume=wall)

permeation_flux = F.SurfaceFlux(field=H, surface=back_surface)
my_model.exports = [inventory, permeation_flux]

# ---- The rest of the script (later chapters) ----------------------------
# The settings are added for you, then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model, filename="expected_result.png")
