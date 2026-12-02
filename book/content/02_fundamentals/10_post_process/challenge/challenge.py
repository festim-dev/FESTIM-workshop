"""
CHALLENGE 10 - Post-processing
==============================

In a permeation experiment, hydrogen is pushed into the front of a thin tungsten wall
and a detector counts what comes out of the back. The simulation is ready to run, but
nobody has told it what to measure, so it gives no numbers back.

Your task: ask FESTIM to record two things at every time step

  1. how much hydrogen there is in the whole wall,
  2. the flux of hydrogen leaving through the back surface.

The hydrogen (H), the wall and its two surfaces (front_surface, back_surface) already
exist - they are imported below, ready for you to use.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Derived quantities" page of the Post-processing
chapter. One possible answer is in solution.py.
"""

import festim as F
from helpers import H, back_surface, front_surface, solve_plot_and_check, wall

# ------------------------------- YOUR TURN -------------------------------
inventory = None

permeation_flux = None
# -------------------------------------------------------------------------

solve_plot_and_check(inventory, permeation_flux)
