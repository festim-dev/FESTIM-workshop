"""
SOLUTION - Measuring how fast tritium leaves the salt
=====================================================

One possible answer to challenge.py, with a k that fits the bubblers.
Running it writes expected_permeator_fit.png next to this file.
"""

import festim as F
import io4dolfinx
from dolfinx import fem
from helpers import run_plot_and_check
from mpi4py import MPI

# ---- The number to change once the model is written -------------------------
# how easily the tritium crosses from the salt into the vanadium
# k = 2.2e-4  # m/s, found by changing it until the model went through the measurements
k = 2.2e-4  # m/s, found by changing it until the model went through the measurements

# ---- Parameters -------------------------------------------------------------
inlet_concentration = 1e13  # T/m3, tritium in the salt that enters the tube
k_back = 2.2e-7  # m/s, how easily the tritium goes back from the vanadium to the salt
recombination = 2.2e-23  # m4/s, how easily two tritium atoms leave the vanadium as T2
tube_file = "test_stand.bp"

# the tritium in the salt and in the vanadium does not have the same concentration
# where they touch, which needs this kind of model
my_model = F.HydrogenTransportProblemDiscontinuous()

# ---- 1. Mesh --------------------------------------------------------------
# The mesh and its tags are read from the file of the tube. "cylindrical" tells FESTIM
# that this 2D slice belongs to a tube.
mesh = io4dolfinx.read_mesh(tube_file, MPI.COMM_WORLD, backend="adios2")
cell_tags = io4dolfinx.read_meshtags(
    tube_file, mesh, meshtag_name="cell_tags", backend="adios2"
)
facet_tags = io4dolfinx.read_meshtags(
    tube_file, mesh, meshtag_name="facet_tags", backend="adios2"
)

my_model.mesh = F.Mesh(mesh, coordinate_system="cylindrical")
my_model.volume_meshtags = cell_tags
my_model.facet_meshtags = facet_tags

# ---- 2. Flow of the salt --------------------------------------------------
# The velocity of the salt (m/s) and its diffusivity (m2/s) are read from the same
# file. An empty field of the right kind is made first, then filled from the file.
velocity = fem.Function(fem.functionspace(mesh, ("Lagrange", 1, (2,))))
io4dolfinx.read_function(tube_file, velocity, name="velocity", backend="adios2")

diffusivity = fem.Function(fem.functionspace(mesh, ("Lagrange", 1)))
io4dolfinx.read_function(tube_file, diffusivity, name="diffusivity", backend="adios2")

# ---- 3. Materials ---------------------------------------------------------
# the diffusivity of the salt is a field, so it is given as D instead of D_0 and E_D
flibe = F.Material(D=diffusivity)
vanadium = F.Material(D_0=3.1e-8, E_D=0.045)

# ---- 4. Subdomains --------------------------------------------------------
# the id is the tag of that volume or surface in the mesh
salt = F.VolumeSubdomain(id=1, material=flibe)
wall = F.VolumeSubdomain(id=2, material=vanadium)
inlet = F.SurfaceSubdomain(id=3)
outlet = F.SurfaceSubdomain(id=4)

# the outside of the wall in front of each of the four bubblers (tags 6, 7, 8 and 9)
bubbler_surfaces = [F.SurfaceSubdomain(id=tag) for tag in [6, 7, 8, 9]]

my_model.subdomains = [salt, wall, inlet, outlet] + bubbler_surfaces

# ---- 5. Species and temperature -------------------------------------------
# the tritium lives in the salt and in the vanadium
tritium = F.Species("T", subdomains=[salt, wall])

my_model.species = [tritium]
my_model.temperature = 973  # K (700 C)

# ---- 6. Interface between the salt and the vanadium -----------------------
# tritium leaves the salt and enters the vanadium with a flux of k * c, and a little
# of it comes back
crossing = F.InterfaceReaction(
    id=5,
    subdomains=[salt, wall],
    reactants=[tritium],
    products=[tritium],
    k_plus=k,
    k_minus=k_back,
)

my_model.interfaces = [crossing]

# ---- 7. Advection ---------------------------------------------------------
# the salt carries the tritium along the tube
carried_by_the_salt = F.AdvectionTerm(
    velocity=velocity, subdomain=salt, species=tritium
)

my_model.drift_terms = [carried_by_the_salt]

# ---- 8. Boundary conditions -----------------------------------------------
# the salt comes in with a known amount of tritium
comes_in = F.FixedConcentrationBC(
    subdomain=inlet, value=inlet_concentration, species=tritium
)

# the salt leaves with whatever tritium is left in it
goes_out = F.OutflowBC(subdomain=outlet, species=tritium)

# On the outside of the wall, two tritium atoms meet and leave together as a T2
# molecule, which the helium carries to the bubbler. The more tritium there is at the
# surface, the more often this happens: the flux is recombination * c * c.
leaves_as_T2 = [
    F.SurfaceReactionBC(
        reactant=[tritium, tritium],
        gas_pressure=0,
        k_r0=recombination,
        E_kr=0,
        k_d0=0,
        E_kd=0,
        subdomain=surface,
    )
    for surface in bubbler_surfaces
]

my_model.boundary_conditions = [comes_in, goes_out] + leaves_as_T2

# ---- 9. Exports -----------------------------------------------------------
# the tritium that crosses the outside of the wall in front of each bubbler (T/s):
# this is what each bubbler collects
to_the_bubblers = [
    F.SurfaceFlux(field=tritium, surface=surface) for surface in bubbler_surfaces
]

my_model.exports = to_the_bubblers

# ---- 10. Settings ---------------------------------------------------------
# steady state: the test stand has been running for a long time
my_settings = F.Settings(atol=1e3, rtol=1e-10, transient=False)

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then my_model.run()), then compares it
# with what the four bubblers collected.
run_plot_and_check(my_model, prefix="expected")
