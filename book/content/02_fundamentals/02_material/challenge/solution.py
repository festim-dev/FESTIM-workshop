"""
SOLUTION 2 - Materials
======================

One possible answer to challenge.py - there are others.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ----------------------------------------------------
vertices = np.concatenate(
    [np.linspace(0, 0.5e-3, 100), np.linspace(0.5e-3, 2e-3, 300)[1:]]
)
my_model.mesh = F.Mesh1D(vertices)

# ---- Materials and subdomains (this chapter) -----------------------------
tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
copper = F.Material(D_0=6.6e-7, E_D=0.39)

# "borders" is where the layer starts and ends, in metres
tungsten_layer = F.VolumeSubdomain1D(id=1, borders=[0, 0.5e-3], material=tungsten)
copper_layer = F.VolumeSubdomain1D(id=2, borders=[0.5e-3, 2e-3], material=copper)

left_surface = F.SurfaceSubdomain1D(id=3, x=0)
right_surface = F.SurfaceSubdomain1D(id=4, x=2e-3)
my_model.subdomains = [tungsten_layer, copper_layer, left_surface, right_surface]

# ---- The rest of the script (later chapters) -----------------------------
finish_solve_plot_and_check(my_model, filename="expected_result.png")
