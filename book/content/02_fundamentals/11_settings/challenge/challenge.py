"""
CHALLENGE 11 - Settings
=======================

In a permeation experiment, hydrogen is pushed into the front of a thin tungsten wall
and a detector counts what comes out of the back. The experiment lasts 400 seconds and
the detector takes one reading every 5 seconds.

Your task: write the settings so that the simulation follows the experiment - same
duration, and one time step per reading.

The concentrations in this problem are very large numbers, so use these tolerances:
an absolute tolerance of 1e8 and a relative tolerance of 1e-10.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Settings" page.
One possible answer is in solution.py.
"""

import festim as F
from helpers import solve_plot_and_check

# ------------------------------- YOUR TURN -------------------------------
my_settings = None
# -------------------------------------------------------------------------

solve_plot_and_check(my_settings)
