"""
SOLUTION 12 - Stepsize
======================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
import numpy as np
from helpers import run_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 1e-3, 201))

# ---- Materials and subdomains (chapter 2) -------------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 1e-3], material=tungsten)
left_surface = F.SurfaceSubdomain1D(id=1, x=0)
right_surface = F.SurfaceSubdomain1D(id=2, x=1e-3)
my_model.subdomains = [wall, left_surface, right_surface]

# ---- Species (chapter 4) ------------------------------------------------
H = F.Species("H")
my_model.species = [H]

# ---- Sources ------------------------------------------------------------
def plasma_pulse(t):
    # hydrogen is thrown into the wall from t = 300 s to t = 320 s
    return 1e20 if 300 < t <= 320 else 0.0


my_model.sources = [F.ParticleSource(value=plasma_pulse, species=H, volume=wall)]

# ---- Boundary conditions (chapter 3) ------------------------------------
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=left_surface, value=0, species=H),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=H),
]

# ---- Temperature (chapter 6) --------------------------------------------
my_model.temperature = 600

# ---- Exports (chapter 10) -----------------------------------------------
# how much hydrogen the wall holds
inventory = F.TotalVolume(field=H, volume=wall)
my_model.exports = [inventory]

# ---- Settings (chapter 11) and stepsize (this chapter) ------------------
my_stepsize = F.Stepsize(
    initial_value=1,  # the first time step, in seconds
    growth_factor=1.2,  # grow by 20 %
    cutback_factor=0.9,  # shrink by 10 %
    target_nb_iterations=4,  # "easy" means fewer iterations than this
    max_stepsize=50,  # never go above 50 s
    milestones=[300, 320],  # times the simulation must stop on exactly
)
my_model.settings = F.Settings(
    atol=1e8, rtol=1e-10, final_time=1000, stepsize=my_stepsize
)

# ---- Run ----------------------------------------------------------------
# The script is now complete. This runs it (my_model.initialise() then my_model.run()),
# plots the result and checks it.
run_plot_and_check(my_model, filename="expected_result.png")
