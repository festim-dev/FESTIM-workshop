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

Your task: create the crack. The block and the hydrogen are already written out in
the script below. The exchange of hydrogen between the crack and the metal, the
temperature and the settings are added for you at the end.

How to run:  python challenge.py        (or press the Run button in VS Code)
Then click on  my_result.png  in this folder to see the result.

Stuck? Everything you need is on the "Transport along a manifold" page.
One possible answer is in solution.py.
"""

import dolfinx
import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check
from mpi4py import MPI

# the hydrogen in the crack and in the metal live on different subdomains,
# which needs this kind of model
my_model = F.HydrogenTransportProblemDiscontinuous()

# ---- Mesh (chapter 1) ---------------------------------------------------
# a 1 m x 1 m square, made with dolfinx
my_model.mesh = F.Mesh(dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 60, 60))

# ---- Materials and subdomains (chapter 2) -------------------------------
metal = F.Material(D_0=1e-3, E_D=0)
block = F.VolumeSubdomain(
    id=1, material=metal, locator=lambda x: np.full_like(x[0], True, dtype=bool)
)
left_surface = F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[0], 0))
right_surface = F.SurfaceSubdomain(id=4, locator=lambda x: np.isclose(x[0], 1))

# ---- The crack (this chapter) -------------------------------------------
# ------------------------------- YOUR TURN -------------------------------
crack = None
# -------------------------------------------------------------------------
my_model.subdomains = [block, crack, left_surface, right_surface]

# ---- Species (chapter 3) ------------------------------------------------
# one species for the hydrogen in the metal, one for the hydrogen in the crack
H_metal = F.Species("H_metal", subdomains=[block])
H_crack = F.Species("H_crack", subdomains=[crack])
my_model.species = [H_metal, H_crack]

# ---- Boundary conditions (chapter 4) ------------------------------------
my_model.boundary_conditions = [
    F.FixedConcentrationBC(subdomain=left_surface, value=1, species=H_metal),
    F.FixedConcentrationBC(subdomain=right_surface, value=0, species=H_metal),
]

# ---- The rest of the script (later chapters) ----------------------------
# The exchange of hydrogen between the crack and the metal, the temperature and the
# settings are added for you, then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model)
