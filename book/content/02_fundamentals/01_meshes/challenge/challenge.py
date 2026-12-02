"""
CHALLENGE 1 - Meshes
====================

Hydrogen flows inside a pipe and soaks into the pipe wall. The wall goes from an inner
radius of 1 mm to an outer radius of 5 mm. The hydrogen comes in from the inside, so
that is where the mesh has to be fine. Everywhere else it can be coarse.

Your task: build a 1D mesh of the pipe wall (from r = 1e-3 m to r = 5e-3 m) that

  * has at least 100 vertices in the first 10 microns (r <= 1.01e-3 m)
  * has no more than 500 vertices in total
  * knows it is a pipe, not a flat slab

Every FESTIM script starts the same way: create a model, then give it a mesh.
The parts of the script you have not met yet are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see your mesh.

Stuck? Everything you need is on the "FESTIM meshes" and "Coordinate systems" pages.
One possible answer is in solution.py.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (this chapter) ------------------------------------------------
# ------------------------------- YOUR TURN -------------------------------
my_mesh = None
# -------------------------------------------------------------------------
my_model.mesh = my_mesh

# ---- The rest of the script (later chapters) ----------------------------
# The material, the subdomains, the species, the boundary conditions, the temperature
# and the settings are added for you, then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model)
