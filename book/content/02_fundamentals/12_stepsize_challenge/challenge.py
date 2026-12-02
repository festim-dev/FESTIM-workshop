"""
CHALLENGE 12 - Stepsize
=======================

A tungsten wall is watched for 1000 seconds. Almost nothing happens, except for one
short plasma pulse that throws hydrogen into the wall from t = 300 s to t = 320 s.

Tiny time steps all the way through would be a waste, and big time steps could jump
right over the pulse. Your task: write a stepsize that

  * starts with a time step of 1 s,
  * grows by 20 % each time the solver finds the step easy (fewer than 4 iterations),
    and shrinks by 10 % when it struggles,
  * never goes above 50 s,
  * stops exactly on the start and on the end of the pulse.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Stepsize" page.
One possible answer is in solution.py.
"""

import festim as F
from helpers import solve_plot_and_check

# ------------------------------- YOUR TURN -------------------------------
my_stepsize = None
# -------------------------------------------------------------------------

solve_plot_and_check(my_stepsize)
