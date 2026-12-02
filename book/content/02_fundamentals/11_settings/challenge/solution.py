"""
SOLUTION 11 - Settings
======================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import solve_plot_and_check

my_settings = F.Settings(
    atol=1e8,  # absolute tolerance
    rtol=1e-10,  # relative tolerance
    final_time=400,  # the experiment lasts 400 s
    stepsize=5,  # one time step for every reading of the detector
)

solve_plot_and_check(my_settings, filename="expected_result.png")
