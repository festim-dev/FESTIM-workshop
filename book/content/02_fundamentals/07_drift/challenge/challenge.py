"""
CHALLENGE 7 - Drift terms
=========================

A closed 1 mm wall is cold on its left side (500 K) and hot on its right side (1000 K).
Hydrogen does not like the heat: the temperature gradient makes it drift towards the
cold side, where it piles up. This is the Soret effect, with Q* = 0.2 eV.

To stop the pile-up, a voltage is applied across the wall. In this material hydrogen
carries a charge of +1, so the electric field pushes it back towards the hot side.

Your task: give the model both drifts at once - the one from the temperature gradient
and the one from the electric field.

The wall, the hydrogen (H) and the electric potential already exist - they are imported
below, ready for you to use. The temperature is already set.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Soret effect" and "Electromigration" pages.
One possible answer is in solution.py.
"""

import festim as F
from helpers import H, potential, solve_plot_and_check, wall

# ------------------------------- YOUR TURN -------------------------------
# Make a list with your two drift terms in it.
drift_terms = None
# -------------------------------------------------------------------------

solve_plot_and_check(drift_terms)
