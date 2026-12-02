"""
CHALLENGE 4 - Species and reactions
===================================

Hydrogen diffuses into a tungsten wall that contains defects. A defect is a trap: a
mobile hydrogen atom can fall into an empty trap and get stuck there, and now and then
a trapped atom escapes again.

    mobile H  +  empty trap   <-->   trapped H

    number of traps          5e25    traps/m3
    trapping rate    k_0     9e-17   m3/s      E_k   0.39  eV
    detrapping rate  p_0     1e13    1/s       E_p   1.2   eV

Your task: add this trap to the model. You need
  1. a species for the trapped hydrogen (it cannot move),
  2. the empty traps, which are simply "all the traps minus the full ones",
  3. the reaction between them.

The mobile hydrogen (mobile_H) and the wall it lives in (wall) already exist - they
are imported below, ready for you to use.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Chemical species" and "Reactions" pages.
One possible answer is in solution.py.
"""

import festim as F
from helpers import mobile_H, solve_plot_and_check, wall

# ------------------------------- YOUR TURN -------------------------------
trapped_H = None

empty_traps = None

trapping = None
# -------------------------------------------------------------------------

solve_plot_and_check(trapped_H, trapping)
