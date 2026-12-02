"""
SOLUTION 3 - Boundary conditions
================================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import H, left_surface, right_surface, solve_plot_and_check

# A value that changes with time is written as a function of t.
plasma = F.ParticleFluxBC(subdomain=left_surface, value=lambda t: 1e17 * t, species=H)

pump = F.FixedConcentrationBC(subdomain=right_surface, value=0, species=H)

boundary_conditions = [plasma, pump]

solve_plot_and_check(boundary_conditions, filename="expected_result.png")
