"""
SOLUTION 4 - Boundary conditions
================================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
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

# ---- Species (chapter 3) ------------------------------------------------
H = F.Species("H")
my_model.species = [H]

# ---- Boundary conditions (this chapter) ---------------------------------
# A value that changes with time is written as a function of t.
plasma = F.ParticleFluxBC(subdomain=left_surface, value=lambda t: 1e17 * t, species=H)

pump = F.FixedConcentrationBC(subdomain=right_surface, value=0, species=H)

boundary_conditions = [plasma, pump]
my_model.boundary_conditions = boundary_conditions

# ---- The rest of the script (later chapters) ----------------------------
# The temperature and the settings are added for you, then the model is run, plotted
# and checked.
finish_solve_plot_and_check(my_model, filename="expected_result.png")
