"""
CHALLENGE 3 - Boundary conditions
=================================

A 0.5 mm tungsten wall faces a plasma on its left side and a vacuum pump on its right.

  * Left surface: the plasma is being ramped up, so the flux of hydrogen coming in
    grows with time. It is 1e17 * t, in H/m2/s, with the time t in seconds.
  * Right surface: the pump removes hydrogen as soon as it arrives, so the
    concentration there stays at zero.

Your task: write the two boundary conditions. The wall, its two surfaces and the
hydrogen species already exist - they are imported below, ready for you to use.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Hydrogen transport: basic" page of the
Boundary conditions chapter. One possible answer is in solution.py.
"""

import festim as F
from helpers import H, left_surface, right_surface, solve_plot_and_check

# ------------------------------- YOUR TURN -------------------------------
# Make a list with your two boundary conditions in it.
boundary_conditions = None
# -------------------------------------------------------------------------

solve_plot_and_check(boundary_conditions)
