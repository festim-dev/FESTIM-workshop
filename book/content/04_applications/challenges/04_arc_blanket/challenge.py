"""
APPLICATION CHALLENGE 4 - Tritium in the blanket of the ARC fusion reactor
==========================================================================

ARC is a design of fusion power plant. Its plasma sits in a metal vacuum vessel, and
the vessel sits in a big tank of molten salt (FLiBe): the blanket. The neutrons of the
plasma make tritium in the salt - the fuel of the reactor. The salt is pumped through
the tank, in at the top and out at the bottom, and carries the tritium out to where it
is collected. But tritium also gets into the metal that the salt touches, stays there,
and can leak through the tank wall. Starting from a clean blanket, the numbers an
engineer wants over the first month are:

        how much tritium leaves through the outlet, ready to be collected?
        how much tritium do the FLiBe, the vacuum vessel, the shield and the tank
        wall hold?
        how much tritium leaks through the tank wall?

The reactor is a torus (a ring), the same all the way around. So only one half of its
cross-section is meshed, in 2D: x is the radius R, y is the height Z. FESTIM is told
that the mesh is "cylindrical", and counts everything around the whole ring.

      Z ^        ..--''''''--.._  <- FLiBe in
        |     .-'  .--------.   '-.
        |    /   .'  vacuum  '.    |
        |   | S |    vessel    |   |__
   axis |   | H |              |      |
    of  |   | I |   (plasma    | FLiBe|
   the  |   | E |    inside)   |    __|
  torus |   | L |              |   |
        |    '.D '.          .'    |
        |      '-.  '--------'  .-'
        |         ''--..____..-'  <- FLiBe out
        +------------------------------> R
          the tank wall is the thin skin all around

The mesh and four fields come ready-made in the file arc_blanket.bp. The fields were
computed beforehand, for 525 MW of fusion power:

    tritium_source      the tritium made by the neutrons (T/m3/s), from a neutronics code
    velocity            the velocity of the FLiBe (m/s), from a fluid dynamics code
    temperature         the temperature (K): the neutrons also heat the FLiBe, which
                        comes in at 800 K (527 C)
    flibe_diffusivity   the diffusivity of tritium in the moving FLiBe (m2/s). The flow
                        is turbulent and stirs the salt, so this is a field too.

Each part of the mesh carries a number, its tag:

    volumes       1   the vacuum vessel        (Inconel)
                  2   the blanket              (FLiBe)
                  3   the shield               (Inconel)
                  4   the tank wall            (Inconel)
    surfaces     12   the outer surface of the tank wall
                 13   the inlet of the FLiBe
                 14   the outlet of the FLiBe
    interfaces   21   between the blanket and the vacuum vessel
                 22   between the blanket and the shield
                 23   between the blanket and the tank wall
                 24   between the shield and the tank wall

                D_0 (m2/s)   E_D (eV)
    Inconel      8.49e-7       0.52
    FLiBe        given as the field flibe_diffusivity

The tritium crosses each interface with a flux of k * c, where c is the concentration
on the side it comes from. The values of k are at the top of the script. They are
made-up but plausible: the ones of the vanadium test stand of challenge 2, used here
for Inconel.

This is a demonstration of the method, not a design. The neutronics and the fluid
dynamics behind the fields are rough, the plasma side of the vacuum vessel lets nothing
through, and the tritium that crosses the tank wall is simply swept away.

Your task: build the FESTIM model, one step at a time. The script below has 11 steps.
Reading the file and the plots are given; every FESTIM object marked None is yours to
write. The lines that hand your objects to the model are already there, and so are
some objects that would only repeat what you have just written.

How to run:  python challenge.py        (or press the Run button in VS Code)
Until every None is replaced, running it tells you what is still to do.
When the model is complete it runs in less than a minute, prints where the tritium
goes, and saves, in this folder:
    my_given_fields.png       the velocity, the temperature and the tritium production
                              that were given
    my_tritium_map.png        the tritium in the FLiBe and in the metal after 30 days
    my_summary.png            the answers: what each region holds and what leaves,
                              over the 30 days

Stuck? Each step names the FESTIM classes it needs, and you have met them in the
Fundamentals chapters and in challenges 2 and 3. One possible answer is in solution.py.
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
# Two F.Material:
#   - the FLiBe: its diffusivity is the field read from the file, so it is given as
#     D=flibe_diffusivity, instead of D_0 and E_D
#   - the Inconel (the metal of the vacuum vessel, the shield and the tank wall), with
#     the D_0 and E_D of the table above
# ------------------------------- YOUR TURN -------------------------------
flibe = None

inconel = None
# -------------------------------------------------------------------------

# ---- 4. Subdomains --------------------------------------------------------
# Four F.VolumeSubdomain (each with its id and its material) and three
# F.SurfaceSubdomain (with their id). The id is the tag of that volume or surface in
# the mesh: see the table of tags above. Two volumes and one surface are yours to write.
# ------------------------------- YOUR TURN -------------------------------
blanket = None

vacuum_vessel = None

outlet = None
# -------------------------------------------------------------------------
shield = F.VolumeSubdomain(id=3, material=inconel)
tank_wall = F.VolumeSubdomain(id=4, material=inconel)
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
# One F.Species. It lives in the four volumes: give them with subdomains=[...]
# ------------------------------- YOUR TURN -------------------------------
tritium = None
# -------------------------------------------------------------------------

my_model.species = [tritium]

# ---- 6. Interfaces --------------------------------------------------------
# Four F.InterfaceReaction, one for each pair of regions that touch. The tritium leaves
# one side and enters the other with a flux of k * c, as in challenges 2 and 3. Three of
# them are written below. Write the one between the blanket and the vacuum vessel
# (tag 21): the same as the next one, with its own id and subdomains.
# ------------------------------- YOUR TURN -------------------------------
blanket_to_vessel = None
# -------------------------------------------------------------------------
# given: the same for the two other walls that the FLiBe touches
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
# given: the shield and the tank wall are the same metal, so the tritium crosses as
# easily one way as the other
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
# Both act in the blanket only.
#   - an F.ParticleSource: the tritium made by the neutrons. Its value is the field
#     tritium_source; it also needs volume and species.
#   - an F.AdvectionTerm: the FLiBe carries the tritium along. It needs the velocity
#     (the field velocity), the subdomain where the FLiBe flows, and the species.
# ------------------------------- YOUR TURN -------------------------------
breeding = None

carried_by_flibe = None
# -------------------------------------------------------------------------

my_model.sources = [breeding]
my_model.drift_terms = [carried_by_flibe]

# ---- 8. Boundary conditions -----------------------------------------------
#   - an F.FixedConcentrationBC on the inlet: the FLiBe comes in clean (value=0)
#   - an F.OutflowBC on the outlet: the FLiBe leaves and takes its tritium with it.
#     It only needs subdomain and species.
# ------------------------------- YOUR TURN -------------------------------
clean_flibe = None

leaves_with_flibe = None
# -------------------------------------------------------------------------
# given: the tritium that gets through the tank wall is swept away
swept_away = F.FixedConcentrationBC(subdomain=outer_surface, value=0, species=tritium)

my_model.boundary_conditions = [clean_flibe, leaves_with_flibe, swept_away]

# ---- 9. Exports -----------------------------------------------------------
#   - an F.SurfaceFlux on the outlet: the tritium that leaves with the FLiBe, which is
#     what the plant can collect
#   - an F.TotalVolume in the blanket: the tritium dissolved in the FLiBe
# ------------------------------- YOUR TURN -------------------------------
outlet_flux = None

tritium_in_flibe = None
# -------------------------------------------------------------------------
# given: the tritium that leaks out through the tank wall, and what each metal part holds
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
# The FLiBe fills up with tritium in minutes, the metal in weeks: the time steps must
# start short and grow.
#   - an F.Stepsize: the first step is 10 s (initial_value). It grows by 20 %
#     (growth_factor=1.2) when the solver needs fewer than 4 iterations
#     (target_nb_iterations), shrinks by 10 % otherwise (cutback_factor=0.9), and never
#     goes above one day (max_stepsize=day). With milestones=[final_time], the last
#     step ends exactly at 30 days.
#   - an F.Settings with an absolute tolerance of 1e8 and a relative tolerance of
#     1e-10, the final_time and your stepsize.
# ------------------------------- YOUR TURN -------------------------------
my_stepsize = None

my_settings = None
# -------------------------------------------------------------------------

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then my_model.run()), prints where the
# tritium goes and makes the figures.
run_plot_and_check(my_model)
