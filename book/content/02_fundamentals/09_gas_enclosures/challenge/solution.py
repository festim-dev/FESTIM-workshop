"""
SOLUTION 9 - Gas enclosures
===========================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import H2, solve_plot_and_check, wall_surface

chamber = F.Enclosure(
    volume=2e-5,
    species=[H2],
    temperature=600,
    surfaces={wall_surface: 1e-2},  # the surface it touches, and the area of that surface
    openings=[F.Pump(pumping_speed=1e-8)],
)

solve_plot_and_check(chamber, filename="expected_result.png")
