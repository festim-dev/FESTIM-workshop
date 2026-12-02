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

The mesh, the boundary conditions and the plot are already taken care of.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Basic functionality" page of the Materials
chapter, and you met 1D subdomains at the end of the Meshes chapter.
One possible answer is in solution.py.
"""

import festim as F
from helpers import solve_plot_and_check

# ------------------------------- YOUR TURN -------------------------------
# Hint: you need F.Material and F.VolumeSubdomain1D
tungsten_layer = None

copper_layer = None
# -------------------------------------------------------------------------

solve_plot_and_check(tungsten_layer, copper_layer)
