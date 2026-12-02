"""
SOLUTION 5 - Initial conditions
===============================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import D, H, solve_plot_and_check, wall

# The same value everywhere: just a number.
hydrogen_start = F.InitialConcentration(value=2e22, species=H, volume=wall)

# A value that changes with position: a function of x, where x[0] is the position in metres.
# It is 0 at x = 0 and 1e22 at x = 1e-3.
deuterium_start = F.InitialConcentration(
    value=lambda x: 1e22 * x[0] / 1e-3, species=D, volume=wall
)

initial_conditions = [hydrogen_start, deuterium_start]

solve_plot_and_check(initial_conditions, filename="expected_result.png")
