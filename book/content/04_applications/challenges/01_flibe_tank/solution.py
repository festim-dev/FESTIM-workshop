"""
SOLUTION - Tritium in a FLiBe storage tank
==========================================

One possible answer to challenge.py.
Running it writes expected_tritium_balance.png, expected_tank_snapshots.png and
expected_tank.gif next to this file.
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
# Tritium dissolves as molecules in the salt (Henry's law) and as atoms in the steel
# (Sieverts' law)
flibe = F.Material(
    D_0=9.3e-7, E_D=0.435, K_S_0=4.76e22, E_K_S=0.363, solubility_law="henry"
)
steel = F.Material(
    D_0=3.7e-7, E_D=0.538, K_S_0=4.94e23, E_K_S=0.136, solubility_law="sievert"
)

# ---- 3. Subdomains --------------------------------------------------------
# the id is the tag of that volume or surface in the mesh
steel_volume = F.VolumeSubdomain(id=1, material=steel)
salt_volume = F.VolumeSubdomain(id=2, material=flibe)
outside = F.SurfaceSubdomain(id=3)

my_model.subdomains = [steel_volume, salt_volume, outside]

# ---- 4. Interface between the salt and the steel --------------------------
# 4 is the tag of the interface in the mesh
interface = F.Interface(
    id=4, subdomains=[steel_volume, salt_volume], method=F.InterfaceMethod.nitsche
)

my_model.interfaces = [interface]

# ---- 5. Species and temperature -------------------------------------------
# the tritium lives in both volumes
tritium = F.Species("T", subdomains=[steel_volume, salt_volume])

my_model.species = [tritium]
my_model.temperature = 823  # K (550 C)

# ---- 6. Initial condition -------------------------------------------------
# the tritium starts in the salt only
tritium_in_the_salt = F.InitialConcentration(
    value=initial_concentration, volume=salt_volume, species=tritium
)

my_model.initial_conditions = [tritium_in_the_salt]

# ---- 7. Radioactive decay -------------------------------------------------
# a reaction with one reactant and no product: the tritium disappears.
# One reaction per volume, E_k = 0 because decay does not depend on the temperature.
decay_in_salt = F.ArrheniusReaction(
    reactant=[tritium], product=[], k_0=decay_constant, E_k=0, volume=salt_volume
)
decay_in_steel = F.ArrheniusReaction(
    reactant=[tritium], product=[], k_0=decay_constant, E_k=0, volume=steel_volume
)

my_model.reactions = [decay_in_salt, decay_in_steel]

# ---- 8. Boundary condition ------------------------------------------------
# the tritium that reaches the outer surface is swept away
swept_away = F.FixedConcentrationBC(subdomain=outside, value=0, species=tritium)

my_model.boundary_conditions = [swept_away]

# ---- 9. Exports -----------------------------------------------------------
tritium_in_salt = F.TotalVolume(field=tritium, volume=salt_volume)
tritium_in_steel = F.TotalVolume(field=tritium, volume=steel_volume)
permeation_flux = F.SurfaceFlux(field=tritium, surface=outside)

my_model.exports = [tritium_in_salt, tritium_in_steel, permeation_flux]

# ---- 10. Settings ---------------------------------------------------------
# one time step per day, for one year
my_settings = F.Settings(atol=1e10, rtol=1e-10, final_time=365 * day, stepsize=day)

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
run_plot_and_check(my_model, prefix="expected")
