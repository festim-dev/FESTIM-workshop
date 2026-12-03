"""
APPLICATION CHALLENGE 1 - Tritium in a FLiBe storage tank
=========================================================

After operation, the molten salt of a breeding blanket is drained into a steel tank.
The tank is full of FLiBe at 550 C, and 1 g of tritium is still dissolved in the salt.
How much of it is left after one year?

The tritium is lost in two ways:
  * it decays (half-life of 12.32 years),
  * it permeates: it diffuses to the wall, crosses the steel and escapes.

            total width 1.1 m
    +-----------------------------+
    |  steel wall (5 cm thick)    |
    |   +---------------------+   |
    |   |                     |   |      FLiBe:  1 m x 1 m, the tritium starts here
    |   |        FLiBe        |   |      steel:  all around it
    |   |                     |   |      outer surface: the tritium that reaches it
    |   +---------------------+   |                     is swept away (c = 0)
    |                             |
    +-----------------------------+

The model is a 2D cross-section of the tank, so every quantity is per metre of depth.
This is a demonstration, not a tank design: the salt does not move, and the wall is
very thick so that it can be seen on the figures.

                 D_0 (m2/s)   E_D (eV)   K_S_0     E_K_S (eV)   solubility law
    FLiBe         9.3e-7       0.435     4.76e22     0.363        "henry"
    steel         3.7e-7       0.538     4.94e23     0.136        "sievert"

The mesh of the tank is ready, in the file tank.msh. As with a mesh made from a CAD
model, each part of it carries a number, its tag:

    volumes       1   the steel wall
                  2   the FLiBe
    surfaces      3   the outer surface of the tank
                  4   the interface between the FLiBe and the steel

Your task: build the FESTIM model, one step at a time. The script below has 11 steps.
The mesh, the numbers and the plots are given; every FESTIM object marked None is
yours to write. The lines that hand your objects to the model are already there.

How to run:  python challenge.py        (or press the Run button in VS Code)
Until every None is replaced, running it tells you what is still to do.
When the model is complete it runs for about 20 seconds and saves, in this folder:
    my_tritium_balance.png    where the tritium is over the year
    my_tank_snapshots.png     the concentration after 1, 30, 180 and 365 days
    my_tank.gif               an animation of the year

Stuck? Each step names the FESTIM classes it needs, and you have met almost all of
them in the Fundamentals chapters. One possible answer is in solution.py.
"""

import dolfinx
import festim as F
import numpy as np
from helpers import run_plot_and_check
from mpi4py import MPI

# ---- Parameters -----------------------------------------------------------
day = 24 * 3600  # s
half_life = 12.32 * 365.25 * day  # s
decay_constant = np.log(2) / half_life  # 1/s

# 1 g of tritium, spread evenly through the salt (T/m3).
# The salt is 1 m x 1 m, and the model is 1 m deep.
atoms_per_gram = 6.022e23 / 3.016
initial_concentration = 1.0 * atoms_per_gram / (1.0 * 1.0)

# the tritium in the salt and in the steel does not have the same concentration at the
# wall, which needs this kind of model
my_model = F.HydrogenTransportProblemDiscontinuous()

# ---- 1. Mesh --------------------------------------------------------------
# The mesh of the tank is read from a file, with its tags: a number on every cell
# (which volume it belongs to) and on every boundary facet (which surface it is on).
mesh_data = dolfinx.io.gmsh.read_from_msh("tank.msh", MPI.COMM_WORLD, gdim=2)

my_model.mesh = F.Mesh(mesh_data.mesh)
my_model.volume_meshtags = mesh_data.cell_tags
my_model.facet_meshtags = mesh_data.facet_tags

# ---- 2. Materials ---------------------------------------------------------
# Two F.Material, with the numbers of the table above. Besides D_0 and E_D, each one
# needs its solubility: K_S_0, E_K_S and solubility_law.
# ------------------------------- YOUR TURN -------------------------------
flibe = None

steel = None
# -------------------------------------------------------------------------

# ---- 3. Subdomains --------------------------------------------------------
# Two F.VolumeSubdomain (each with its id and its material) and one F.SurfaceSubdomain
# (with its id). The id is the tag of that volume or surface in the mesh: see the
# table of tags above.
# ------------------------------- YOUR TURN -------------------------------
steel_volume = None

salt_volume = None

outside = None
# -------------------------------------------------------------------------

my_model.subdomains = [steel_volume, salt_volume, outside]

# ---- 4. Interface between the salt and the steel --------------------------
# An F.Interface with its id (its tag in the mesh), the two volumes it separates
# (subdomains=[...]), and method=F.InterfaceMethod.nitsche
# ------------------------------- YOUR TURN -------------------------------
interface = None
# -------------------------------------------------------------------------

my_model.interfaces = [interface]

# ---- 5. Species and temperature -------------------------------------------
# One F.Species. It lives in both volumes: give them with subdomains=[...]
# ------------------------------- YOUR TURN -------------------------------
tritium = None
# -------------------------------------------------------------------------

my_model.species = [tritium]
my_model.temperature = 823  # K (550 C)

# ---- 6. Initial condition -------------------------------------------------
# An F.InitialConcentration: the tritium starts in the salt only, at
# initial_concentration
# ------------------------------- YOUR TURN -------------------------------
tritium_in_the_salt = None
# -------------------------------------------------------------------------

my_model.initial_conditions = [tritium_in_the_salt]

# ---- 7. Radioactive decay -------------------------------------------------
# Decay is a reaction with one reactant and no product (product=[]): the tritium
# disappears. Its rate is k_0=decay_constant, with E_k=0 because decay does not
# depend on the temperature. An F.ArrheniusReaction acts in one volume, so two are
# needed.
# ------------------------------- YOUR TURN -------------------------------
decay_in_salt = None

decay_in_steel = None
# -------------------------------------------------------------------------

my_model.reactions = [decay_in_salt, decay_in_steel]

# ---- 8. Boundary condition ------------------------------------------------
# An F.FixedConcentrationBC: the tritium that reaches the outer surface is swept away
# ------------------------------- YOUR TURN -------------------------------
swept_away = None
# -------------------------------------------------------------------------

my_model.boundary_conditions = [swept_away]

# ---- 9. Exports -----------------------------------------------------------
# Two F.TotalVolume (the tritium in the salt, the tritium in the steel) and one
# F.SurfaceFlux (the tritium leaving through the outer surface)
# ------------------------------- YOUR TURN -------------------------------
tritium_in_salt = None

tritium_in_steel = None

permeation_flux = None
# -------------------------------------------------------------------------

my_model.exports = [tritium_in_salt, tritium_in_steel, permeation_flux]

# ---- 10. Settings ---------------------------------------------------------
# An F.Settings: one year (365 days), one time step per day, with an absolute
# tolerance of 1e10 and a relative tolerance of 1e-10. Times are in seconds.
# ------------------------------- YOUR TURN -------------------------------
my_settings = None
# -------------------------------------------------------------------------

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then one time step after another),
# makes the figures and checks the tritium balance.
run_plot_and_check(my_model)
