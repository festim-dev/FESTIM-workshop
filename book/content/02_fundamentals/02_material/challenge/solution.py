"""
SOLUTION 2 - Materials
======================

One possible answer to challenge.py - there are others.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import solve_plot_and_check

tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
copper = F.Material(D_0=6.6e-7, E_D=0.39)

# "borders" is where the layer starts and ends, in metres
tungsten_layer = F.VolumeSubdomain1D(id=1, borders=[0, 0.5e-3], material=tungsten)
copper_layer = F.VolumeSubdomain1D(id=2, borders=[0.5e-3, 2e-3], material=copper)

solve_plot_and_check(tungsten_layer, copper_layer, filename="expected_result.png")
