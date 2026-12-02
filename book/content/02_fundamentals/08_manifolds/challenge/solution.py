"""
SOLUTION 8 - Manifolds
======================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
import numpy as np
from helpers import solve_plot_and_check

crack = F.VolumeSubdomain(
    id=2,
    material=F.Material(D_0=5e-2, E_D=0),
    dim=1,  # a line inside a 2D mesh
    locator=lambda x: np.isclose(x[1], 0.3),  # x[1] is the height y
)

solve_plot_and_check(crack, filename="expected_result.png")
