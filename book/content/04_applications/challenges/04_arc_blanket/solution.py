"""
SOLUTION - Tritium in the blanket of the ARC fusion reactor
===========================================================

One possible answer to challenge.py.
Running it writes expected_given_fields.png, expected_tritium_map.png and
expected_summary.png next to this file.
"""

import festim as F
import io4dolfinx
from dolfinx import fem
from helpers import run_plot_and_check
from mpi4py import MPI

# ---- Parameters -------------------------------------------------------------
day = 24 * 3600  # s
final_time = 30 * day  # s, the first month of operation

# How easily the tritium crosses each interface (m/s). These are made-up but plausible
# numbers: the ones of the vanadium test stand of challenge 2, used here for Inconel.
k = 2.2e-4  # from the FLiBe into the Inconel
k_back = 2.2e-7  # back from the Inconel into the FLiBe
k_metal = 1e-3  # between the shield and the tank wall, the same both ways

# the tritium does not have the same concentration on the two sides of an interface,
# which needs this kind of model
my_model = F.HydrogenTransportProblemDiscontinuous()

# ---- 1. Mesh --------------------------------------------------------------
# The mesh and its tags are read from the file. "cylindrical" tells FESTIM that this 2D
# shape is turned around the axis to make the whole reactor.
mesh = io4dolfinx.read_mesh("arc_blanket.bp", MPI.COMM_WORLD, backend="adios2")
cell_tags = io4dolfinx.read_meshtags(
    "arc_blanket.bp", mesh, meshtag_name="cell_tags", backend="adios2"
)
facet_tags = io4dolfinx.read_meshtags(
    "arc_blanket.bp", mesh, meshtag_name="facet_tags", backend="adios2"
)

my_model.mesh = F.Mesh(mesh, coordinate_system="cylindrical")
my_model.volume_meshtags = cell_tags
my_model.facet_meshtags = facet_tags

# ---- 2. The fields computed beforehand ------------------------------------
# Four fields are read from the same file. An empty field of the right kind is made
# first, then filled from the file.
# the velocity of the FLiBe (m/s)
velocity = fem.Function(fem.functionspace(mesh, ("Lagrange", 1, (2,))))
io4dolfinx.read_function("arc_blanket.bp", velocity, name="velocity", backend="adios2")

# the temperature (K)
temperature = fem.Function(fem.functionspace(mesh, ("Lagrange", 1)))
io4dolfinx.read_function("arc_blanket.bp", temperature, name="temperature", backend="adios2")

# the diffusivity of tritium in the moving FLiBe (m2/s): the flow is turbulent and
# stirs the salt, so it is not one number but a field
flibe_diffusivity = fem.Function(fem.functionspace(mesh, ("Lagrange", 1)))
io4dolfinx.read_function(
    "arc_blanket.bp", flibe_diffusivity, name="flibe_diffusivity", backend="adios2"
)

# the tritium made by the neutrons (T/m3/s)
tritium_source = fem.Function(fem.functionspace(mesh, ("Lagrange", 1)))
io4dolfinx.read_function(
    "arc_blanket.bp", tritium_source, name="tritium_source", backend="adios2"
)

# the temperature is a field: FESTIM uses it to work out the diffusivity of the Inconel
# at every point
my_model.temperature = temperature

# ---- 3. Materials ---------------------------------------------------------
# the diffusivity of the salt is a field, so it is given as D instead of D_0 and E_D
flibe = F.Material(D=flibe_diffusivity)
inconel = F.Material(D_0=8.49e-7, E_D=0.52)

# ---- 4. Subdomains --------------------------------------------------------
# the id is the tag of that volume or surface in the mesh
blanket = F.VolumeSubdomain(id=2, material=flibe)
vacuum_vessel = F.VolumeSubdomain(id=1, material=inconel)
shield = F.VolumeSubdomain(id=3, material=inconel)
tank_wall = F.VolumeSubdomain(id=4, material=inconel)

outlet = F.SurfaceSubdomain(id=14)
outer_surface = F.SurfaceSubdomain(id=12)
inlet = F.SurfaceSubdomain(id=13)

my_model.subdomains = [
    blanket,
    vacuum_vessel,
    shield,
    tank_wall,
    outer_surface,
    inlet,
    outlet,
]

# ---- 5. Species -----------------------------------------------------------
# the tritium lives in the four volumes
tritium = F.Species("T", subdomains=[blanket, vacuum_vessel, shield, tank_wall])

my_model.species = [tritium]

# ---- 6. Interfaces --------------------------------------------------------
# the tritium leaves the FLiBe and enters the vacuum vessel with a flux of k * c, and
# a little of it comes back
blanket_to_vessel = F.InterfaceReaction(
    id=21,
    subdomains=[blanket, vacuum_vessel],
    reactants=[tritium],
    products=[tritium],
    k_plus=k,
    k_minus=k_back,
)
# the same for the two other walls that the FLiBe touches
blanket_to_shield = F.InterfaceReaction(
    id=22,
    subdomains=[blanket, shield],
    reactants=[tritium],
    products=[tritium],
    k_plus=k,
    k_minus=k_back,
)
blanket_to_wall = F.InterfaceReaction(
    id=23,
    subdomains=[blanket, tank_wall],
    reactants=[tritium],
    products=[tritium],
    k_plus=k,
    k_minus=k_back,
)
# the shield and the tank wall are the same metal: the tritium crosses as easily one
# way as the other
shield_to_wall = F.InterfaceReaction(
    id=24,
    subdomains=[shield, tank_wall],
    reactants=[tritium],
    products=[tritium],
    k_plus=k_metal,
    k_minus=k_metal,
)

my_model.interfaces = [
    blanket_to_vessel,
    blanket_to_shield,
    blanket_to_wall,
    shield_to_wall,
]

# ---- 7. Tritium source and advection --------------------------------------
# the neutrons make tritium in the FLiBe, and the FLiBe carries it along
breeding = F.ParticleSource(value=tritium_source, volume=blanket, species=tritium)
carried_by_flibe = F.AdvectionTerm(velocity=velocity, subdomain=blanket, species=tritium)

my_model.sources = [breeding]
my_model.drift_terms = [carried_by_flibe]

# ---- 8. Boundary conditions -----------------------------------------------
# the FLiBe that comes in is clean
clean_flibe = F.FixedConcentrationBC(subdomain=inlet, value=0, species=tritium)
# the FLiBe leaves and takes its tritium with it
leaves_with_flibe = F.OutflowBC(subdomain=outlet, species=tritium)
# the tritium that gets through the tank wall is swept away
swept_away = F.FixedConcentrationBC(subdomain=outer_surface, value=0, species=tritium)

my_model.boundary_conditions = [clean_flibe, leaves_with_flibe, swept_away]

# ---- 9. Exports -----------------------------------------------------------
# the tritium that leaves with the FLiBe: what the plant can collect
outlet_flux = F.SurfaceFlux(field=tritium, surface=outlet)
# the tritium dissolved in the FLiBe
tritium_in_flibe = F.TotalVolume(field=tritium, volume=blanket)
# the tritium that leaks out through the tank wall, and what each metal part holds
permeation_flux = F.SurfaceFlux(field=tritium, surface=outer_surface)
tritium_in_vessel = F.TotalVolume(field=tritium, volume=vacuum_vessel)
tritium_in_shield = F.TotalVolume(field=tritium, volume=shield)
tritium_in_wall = F.TotalVolume(field=tritium, volume=tank_wall)

my_model.exports = [
    outlet_flux,
    tritium_in_flibe,
    permeation_flux,
    tritium_in_vessel,
    tritium_in_shield,
    tritium_in_wall,
]

# ---- 10. Settings ---------------------------------------------------------
# the first steps are short, to follow the FLiBe filling up with tritium (minutes), and
# they grow to follow the metal (weeks)
my_stepsize = F.Stepsize(
    initial_value=10,  # the first time step, in seconds
    growth_factor=1.2,  # grow by 20 %
    cutback_factor=0.9,  # shrink by 10 %
    target_nb_iterations=4,  # "easy" means fewer iterations than this
    max_stepsize=day,  # never go above one day
    milestones=[final_time],  # the last step ends exactly at 30 days
)
my_settings = F.Settings(atol=1e8, rtol=1e-10, final_time=final_time, stepsize=my_stepsize)

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then my_model.run()), prints where the
# tritium goes and makes the figures.
run_plot_and_check(my_model, prefix="expected")
