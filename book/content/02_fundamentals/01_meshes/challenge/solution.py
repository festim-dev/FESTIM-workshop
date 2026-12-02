"""
SOLUTION 1 - Meshes
===================

One possible answer to challenge.py - there are many others.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
import numpy as np
from helpers import plot_and_check

# A fine region for the first 10 microns, then a coarse region for the rest.
# The coarse part skips its first point so that r = 1.01e-3 does not appear twice.
vertices = np.concatenate(
    [
        np.linspace(1e-3, 1.01e-3, num=150),
        np.linspace(1.01e-3, 5e-3, num=200)[1:],
    ]
)

# "cylindrical" tells FESTIM that the coordinate is a radius.
my_mesh = F.Mesh1D(vertices=vertices, coordinate_system="cylindrical")

plot_and_check(my_mesh, filename="expected_result.png")
