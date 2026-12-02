"""
CHALLENGE 2 - Materials
=======================

A copper heat sink is protected by a tungsten coating. Hydrogen enters through the
tungsten on the left and leaves through the copper on the right.

    x = 0            x = 0.5 mm                              x = 2 mm
      |   tungsten   |                copper                 |

                 D_0 (m2/s)    E_D (eV)
    tungsten      4.1e-7         0.39
    copper        6.6e-7         0.39

Your task: describe the two layers to FESTIM. For each one, make a material and a
volume subdomain that says where that material is. Positions are in metres.

The script below is a FESTIM script in the making: the mesh from chapter 1 is
already written out, and the parts you have not met yet are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Basic functionality" page of the Materials
chapter, and you met 1D subdomains at the end of the Meshes chapter.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ----------------------------------------------------
# the interface at 0.5 mm is a vertex, so every cell is entirely in one material
vertices = np.concatenate(
    [np.linspace(0, 0.5e-3, 100), np.linspace(0.5e-3, 2e-3, 300)[1:]]
)
my_model.mesh = F.Mesh1D(vertices)

# ---- Materials and subdomains (this chapter) -----------------------------
# ------------------------------- YOUR TURN -------------------------------
# Hint: you need F.Material and F.VolumeSubdomain1D
tungsten_layer = None

copper_layer = None
# -------------------------------------------------------------------------

left_surface = F.SurfaceSubdomain1D(id=3, x=0)
right_surface = F.SurfaceSubdomain1D(id=4, x=2e-3)
my_model.subdomains = [tungsten_layer, copper_layer, left_surface, right_surface]

# ---- The rest of the script (later chapters) -----------------------------
# The species, boundary conditions, temperature and settings are added for you,
# then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model)
