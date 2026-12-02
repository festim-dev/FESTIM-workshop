"""
CHALLENGE 5 - Initial conditions
================================

A 1 mm tungsten wall has been sitting in gas and is now put under vacuum, so
everything inside it slowly leaks out through both surfaces. At the start:

  * Hydrogen is spread evenly through the wall: 2e22 H/m3 everywhere.
  * Deuterium only came in from the right. There is none at the left surface (x = 0),
    1e22 D/m3 at the right surface (x = 1e-3 m), and a straight line in between.

Your task: write the two initial conditions. The wall and the two species (H and D)
already exist - they are imported below, ready for you to use.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Concentration" page of the Initial conditions
chapter. One possible answer is in solution.py.
"""

import festim as F
from helpers import D, H, solve_plot_and_check, wall

# ------------------------------- YOUR TURN -------------------------------
# Make a list with your two initial conditions in it.
initial_conditions = None
# -------------------------------------------------------------------------

solve_plot_and_check(initial_conditions)
