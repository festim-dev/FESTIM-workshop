"""
SOLUTION 5 - Initial conditions
===============================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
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

# ---- Species (chapter 3) ------------------------------------------------
H = F.Species("H")
D = F.Species("D")
my_model.species = [H, D]

# ---- Boundary conditions (chapter 4) ------------------------------------
# both surfaces face a vacuum, so both gases leak out of both sides
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=left_surface, value=0, species=H),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=H),
    F.FixedConcentrationBC(subdomain=left_surface, value=0, species=D),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=D),
]

# ---- Initial conditions (this chapter) ----------------------------------
# The same value everywhere: just a number.
hydrogen_start = F.InitialConcentration(value=2e22, species=H, volume=wall)

# A value that changes with position: a function of x, where x[0] is the position in metres.
# It is 0 at x = 0 and 1e22 at x = 1e-3.
deuterium_start = F.InitialConcentration(
    value=lambda x: 1e22 * x[0] / 1e-3, species=D, volume=wall
)

initial_conditions = [hydrogen_start, deuterium_start]
my_model.initial_conditions = initial_conditions

# ---- The rest of the script (later chapters) ----------------------------
# The temperature and the settings are added for you, then the model is run, plotted
# and checked.
finish_solve_plot_and_check(my_model, filename="expected_result.png")
