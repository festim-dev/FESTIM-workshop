"""
SOLUTION 10 - Post-processing
=============================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import H, back_surface, front_surface, solve_plot_and_check, wall

# "Total" adds up the hydrogen over the whole volume ("Average" would divide by its size).
inventory = F.TotalVolume(field=H, volume=wall)

permeation_flux = F.SurfaceFlux(field=H, surface=back_surface)

solve_plot_and_check(inventory, permeation_flux, filename="expected_result.png")
