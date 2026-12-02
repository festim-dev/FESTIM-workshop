"""
CHALLENGE 8 - Manifolds
=======================

Hydrogen crosses a 1 m x 1 m block of metal from its left side to its right side.
The block has a thin crack in it, and hydrogen travels much faster along the crack
than through the metal:

    y = 1  +---------------------------+
           |                           |
           |          metal            |
           |                           |
  y = 0.3  |- - - - - crack - - - - - -|     the crack runs all the way from
           |                           |     the left side to the right side
    y = 0  +---------------------------+
          x = 0                      x = 1

    diffusion along the crack:   D_0 = 5e-2 m2/s,   E_D = 0

The crack is far too thin to be meshed, so it is described as a line.

Your task: create the crack. The block, the hydrogen and the exchange between the
crack and the metal are already taken care of.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Transport along a manifold" page.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import solve_plot_and_check

# ------------------------------- YOUR TURN -------------------------------
crack = None
# -------------------------------------------------------------------------

solve_plot_and_check(crack)
