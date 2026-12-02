"""
SOLUTION 12 - Stepsize
======================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import solve_plot_and_check

my_stepsize = F.Stepsize(
    initial_value=1,  # the first time step, in seconds
    growth_factor=1.2,  # grow by 20 %
    cutback_factor=0.9,  # shrink by 10 %
    target_nb_iterations=4,  # "easy" means fewer iterations than this
    max_stepsize=50,  # never go above 50 s
    milestones=[300, 320],  # times the simulation must stop on exactly
)

solve_plot_and_check(my_stepsize, filename="expected_result.png")
