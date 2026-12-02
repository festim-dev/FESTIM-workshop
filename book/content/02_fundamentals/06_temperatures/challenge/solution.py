"""
SOLUTION 6 - Temperature
========================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 10e-6, 201))

# ---- Materials and subdomains (chapter 2) -------------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 10e-6], material=tungsten)
left_surface = F.SurfaceSubdomain1D(id=1, x=0)
right_surface = F.SurfaceSubdomain1D(id=2, x=10e-6)
my_model.subdomains = [wall, left_surface, right_surface]

# ---- Species and reactions (chapter 4) ----------------------------------
mobile_H = F.Species("H")
trapped_H = F.Species("trapped_H", mobile=False)
empty_traps = F.ImplicitSpecies(n=5e25, others=[trapped_H])
my_model.species = [mobile_H, trapped_H]

my_model.reactions = [
    F.ArrheniusReaction(
        reactant=[mobile_H, empty_traps],
        product=[trapped_H],
        k_0=9e-17,
        E_k=0.39,
        p_0=1e13,
        E_p=1.2,
        volume=wall,
    )
]

# ---- Boundary conditions (chapter 3) ------------------------------------
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=left_surface, value=0, species=mobile_H),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=mobile_H),
]

# ---- Initial conditions (chapter 5) -------------------------------------
# the sample starts with its traps partly full and no mobile hydrogen
my_model.initial_conditions = [
    F.InitialConcentration(value=2e25, species=trapped_H, volume=wall)
]

# ---- Temperature (this chapter) -----------------------------------------
# A temperature that changes with time is written as a function of t (in seconds).
temperature = lambda t: 300 + 2 * t
my_model.temperature = temperature

# ---- The rest of the script (later chapters) ----------------------------
# The detector (the flux leaving the sample) and the settings are added for you, then
# the model is run, plotted and checked.
finish_solve_plot_and_check(my_model, filename="expected_result.png")
