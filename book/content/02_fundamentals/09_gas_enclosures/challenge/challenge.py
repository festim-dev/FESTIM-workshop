"""
CHALLENGE 9 - Gas enclosures
============================

A wall full of hydrogen sits next to a small, empty vacuum chamber. Hydrogen leaks out
of the wall into the chamber as H2 gas, so the pressure in the chamber rises. A small
pump is attached to the chamber and slowly removes the gas again.

    chamber volume                          2e-5  m3
    chamber temperature                     600   K
    area of the wall facing the chamber     1e-2  m2
    pumping speed                           1e-8  m3/s

Your task: create the chamber, with its pump.

The gas (H2) and the surface of the wall that faces the chamber (wall_surface) already
exist - they are imported below, ready for you to use.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Filling an enclosure" and "Openings" pages.
One possible answer is in solution.py.
"""

import festim as F
from helpers import H2, solve_plot_and_check, wall_surface

# ------------------------------- YOUR TURN -------------------------------
chamber = None
# -------------------------------------------------------------------------

solve_plot_and_check(chamber)
