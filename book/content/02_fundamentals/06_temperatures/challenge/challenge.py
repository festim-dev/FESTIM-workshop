"""
CHALLENGE 6 - Temperature
=========================

A small tungsten sample has hydrogen stuck in its traps. To find out how strongly the
hydrogen is held, the sample is put in an oven and slowly heated while a detector
counts the hydrogen coming out. This experiment is called thermal desorption.

The oven starts at 300 K and heats up by 2 K every second.

Your task: tell FESTIM the temperature of the sample. The sample and its traps are
already written out in the script below - you have met every line of it in the
previous chapters. The detector and the settings are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Basic functionality" page of the Temperature
chapter. One possible answer is in solution.py.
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

# ---- Species and reactions (chapter 3) ----------------------------------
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

# ---- Boundary conditions (chapter 4) ------------------------------------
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
# ------------------------------- YOUR TURN -------------------------------
temperature = None
# -------------------------------------------------------------------------
my_model.temperature = temperature

# ---- The rest of the script (later chapters) ----------------------------
# The detector (the flux leaving the sample) and the settings are added for you, then
# the model is run, plotted and checked.
finish_solve_plot_and_check(my_model)
