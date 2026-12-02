"""
SOLUTION 8 - Manifolds
======================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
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
crack = F.VolumeSubdomain(
    id=2,
    material=F.Material(D_0=5e-2, E_D=0),
    dim=1,  # a line inside a 2D mesh
    locator=lambda x: np.isclose(x[1], 0.3),  # x[1] is the height y
)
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
finish_solve_plot_and_check(my_model, filename="expected_result.png")
