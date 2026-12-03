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

The wall, the hydrogen (H), the temperature and the electric potential are already
written out in the script below, ready for you to use. The settings, which you have
not met yet, are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Soret effect" and "Electromigration" pages.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 1e-3, 201))

# ---- Materials and subdomains (chapter 2) -------------------------------
material = F.Material(D_0=1e-7, E_D=0.2)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 1e-3], material=material)
my_model.subdomains = [wall]  # no surfaces: nothing can get in or out

# ---- Species (chapter 3) ------------------------------------------------
H = F.Species("H")
my_model.species = [H]

# ---- Initial conditions (chapter 5) -------------------------------------
# the hydrogen starts spread evenly through the wall
my_model.initial_conditions = [F.InitialConcentration(value=1, species=H, volume=wall)]

# ---- Temperature (chapter 6) --------------------------------------------
# 500 K on the left, rising in a straight line to 1000 K on the right
my_model.temperature = lambda x: 500 + 500 * x[0] / 1e-3

# ---- Drift terms (this chapter) -----------------------------------------
def potential(x):
    # the electric potential in the wall: 0.1 V on the left, falling to 0 V on the right
    return 0.1 * (1 - x[0] / 1e-3)


# ------------------------------- YOUR TURN -------------------------------
# Make a list with your two drift terms in it.
drift_terms = None
# -------------------------------------------------------------------------
my_model.drift_terms = drift_terms

# ---- The rest of the script (later chapters) ----------------------------
# The settings are added for you, then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model)
