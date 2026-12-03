"""
SOLUTION - Tritium in a heat exchanger
======================================

One possible answer to challenge.py.
Running it writes expected_flow_fields.png, expected_tritium_map.png and
expected_summary.png next to this file.
"""

import festim as F
import io4dolfinx
from dolfinx import fem
from helpers import run_plot_and_check
from mpi4py import MPI

# ---- Parameters -------------------------------------------------------------
inlet_concentration = 1e20  # T/m3, tritium in the FLiBe that arrives
k_back = 2.2e-7  # m/s, how easily the tritium goes back from the vanadium to the FLiBe
k_nitrate = 1e-6  # m/s, how easily it crosses from the vanadium into the nitrate salt

# how easily the tritium crosses from the FLiBe into the vanadium: the value found on the
# test stand of challenge 2
k = 2.2e-4  # m/s

# the tritium does not have the same concentration on the two sides of an interface,
# which needs this kind of model
my_model = F.HydrogenTransportProblemDiscontinuous()

# ---- 1. Mesh --------------------------------------------------------------
# The mesh and its tags are read from the file.
mesh = io4dolfinx.read_mesh("heat_exchanger.bp", MPI.COMM_WORLD, backend="adios2")
cell_tags = io4dolfinx.read_meshtags(
    "heat_exchanger.bp", mesh, meshtag_name="cell_tags", backend="adios2"
)
facet_tags = io4dolfinx.read_meshtags(
    "heat_exchanger.bp", mesh, meshtag_name="facet_tags", backend="adios2"
)

my_model.mesh = F.Mesh(mesh)
my_model.volume_meshtags = cell_tags
my_model.facet_meshtags = facet_tags

# ---- 2. Velocity and temperature ------------------------------------------
# The velocity of the two salts (m/s) and the temperature (K) are read from the same
# file. An empty field of the right kind is made first, then filled from the file.
velocity = fem.Function(fem.functionspace(mesh, ("Lagrange", 1, (2,))))
io4dolfinx.read_function("heat_exchanger.bp", velocity, name="velocity", backend="adios2")

temperature = fem.Function(fem.functionspace(mesh, ("Lagrange", 1)))
io4dolfinx.read_function(
    "heat_exchanger.bp", temperature, name="temperature", backend="adios2"
)

# the temperature is not one number here but a field: hot where the FLiBe comes in,
# cooler where the nitrate salt comes in. FESTIM uses it to work out the diffusivity
# at every point.
my_model.temperature = temperature

# ---- 3. Materials ---------------------------------------------------------
flibe = F.Material(D_0=9.3e-7, E_D=0.435)
vanadium = F.Material(D_0=3.1e-8, E_D=0.045)
nitrate_salt = F.Material(D_0=2e-7, E_D=0.3)

# ---- 4. Subdomains --------------------------------------------------------
# the ids are the tags of the mesh
flibe_volume = F.VolumeSubdomain(id=1, material=flibe)
vanadium_volume = F.VolumeSubdomain(id=2, material=vanadium)
nitrate_volume = F.VolumeSubdomain(id=3, material=nitrate_salt)
flibe_inlet = F.SurfaceSubdomain(id=4)
flibe_outlet = F.SurfaceSubdomain(id=5)
nitrate_inlet = F.SurfaceSubdomain(id=6)
nitrate_outlet = F.SurfaceSubdomain(id=7)

my_model.subdomains = [
    flibe_volume,
    vanadium_volume,
    nitrate_volume,
    flibe_inlet,
    flibe_outlet,
    nitrate_inlet,
    nitrate_outlet,
]

# ---- 5. Species -----------------------------------------------------------
# the tritium lives in the three volumes
tritium = F.Species("T", subdomains=[flibe_volume, vanadium_volume, nitrate_volume])

my_model.species = [tritium]

# ---- 6. Interfaces --------------------------------------------------------
# as on the test stand: the tritium leaves the FLiBe and enters the vanadium with a
# flux of k * c, and a little of it comes back
flibe_to_vanadium = F.InterfaceReaction(
    id=8,
    subdomains=[flibe_volume, vanadium_volume],
    reactants=[tritium],
    products=[tritium],
    k_plus=k,
    k_minus=k_back,
)
# on the other side of the wall, with its own rate. The nitrate salt keeps the tritium.
vanadium_to_nitrate = F.InterfaceReaction(
    id=9,
    subdomains=[vanadium_volume, nitrate_volume],
    reactants=[tritium],
    products=[tritium],
    k_plus=k_nitrate,
    k_minus=0,
)

my_model.interfaces = [flibe_to_vanadium, vanadium_to_nitrate]

# ---- 7. Advection ---------------------------------------------------------
# each salt carries the tritium along with it. The velocity field covers both: to the
# right in the FLiBe, to the left in the nitrate salt.
carried_by_flibe = F.AdvectionTerm(
    velocity=velocity, subdomain=flibe_volume, species=tritium
)
carried_by_nitrate = F.AdvectionTerm(
    velocity=velocity, subdomain=nitrate_volume, species=tritium
)

my_model.drift_terms = [carried_by_flibe, carried_by_nitrate]

# ---- 8. Boundary conditions -----------------------------------------------
# the FLiBe arrives with tritium in it, the nitrate salt arrives clean
flibe_comes_in = F.FixedConcentrationBC(
    subdomain=flibe_inlet, value=inlet_concentration, species=tritium
)
nitrate_comes_in = F.FixedConcentrationBC(
    subdomain=nitrate_inlet, value=0, species=tritium
)
# each salt leaves and takes its tritium with it
flibe_leaves = F.OutflowBC(subdomain=flibe_outlet, species=tritium)
nitrate_leaves = F.OutflowBC(subdomain=nitrate_outlet, species=tritium)

my_model.boundary_conditions = [
    flibe_comes_in,
    nitrate_comes_in,
    flibe_leaves,
    nitrate_leaves,
]

# ---- 9. Exports -----------------------------------------------------------
tritium_in = F.SurfaceFlux(field=tritium, surface=flibe_inlet)
tritium_out_with_flibe = F.SurfaceFlux(field=tritium, surface=flibe_outlet)
# the number the engineer asked for
tritium_out_with_nitrate = F.SurfaceFlux(field=tritium, surface=nitrate_outlet)
# and what the wall holds
tritium_in_vanadium = F.TotalVolume(field=tritium, volume=vanadium_volume)

my_model.exports = [
    tritium_in,
    tritium_out_with_flibe,
    tritium_out_with_nitrate,
    tritium_in_vanadium,
]

# ---- 10. Settings ---------------------------------------------------------
# steady state: what the exchanger settles to, with no time steps
my_settings = F.Settings(atol=1e10, rtol=1e-10, transient=False)

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then my_model.run()), prints where the
# tritium goes and makes the figures.
run_plot_and_check(my_model, prefix="expected")
