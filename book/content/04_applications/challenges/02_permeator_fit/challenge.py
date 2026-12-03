"""
APPLICATION CHALLENGE 2 - Measuring how fast tritium leaves the salt
====================================================================

The FLiBe of a breeding blanket carries the tritium it has bred. Wherever the salt
flows along a metal wall, some of that tritium goes from the salt into the metal,
crosses it and escapes. In a permeator this is wanted; in a heat exchanger it is a leak.
Either way, a designer needs to know how fast it happens.

Nobody can tell without measuring it, so a test stand was built: one vanadium tube,
24 m long, coiled in an oven at 700 C. The outside of the tube is split in four
sections of 6 m. Each section is swept by its own stream of helium, which ends in its
own bubbler, where the tritium is trapped and counted.

        bubbler 1     bubbler 2     bubbler 3     bubbler 4
            ^             ^             ^             ^         helium sweep gas
       ====================================================     vanadium wall, 0.5 mm
        salt in      FLiBe, 4 m/s    ->    ->       salt out    r = 0.003 m
        c = 1e13 T/m3
       - - - - - - - - - - - - - - - - - - - - - - - - - - -    r = 0 (axis of the tube)
       z = 0       6 m          12 m          18 m       24 m

Every hour, for 8 hours, the tritium collected so far by each bubbler was counted.
These measurements are in the file bubbler_measurements.csv.

Where the salt touches the vanadium, tritium crosses from one to the other. The flux
that goes from the salt into the vanadium is proportional to the tritium concentration
c in the salt there:

        flux = k * c        k in m/s

The number k says how easily the tritium gets out of the salt. Nobody knows it: it is
what the test stand is for. (A little tritium also goes back the other way, and on the
outside of the wall it leaves the vanadium as T2 gas: those two rates are known, and
given in the script.)

Your task has two parts:
  1. Build a FESTIM model of the test stand.
  2. Find k by hand: run the script, look at how far the model is from the bubblers,
     change k, run again... until the model goes through the measurements.
Keep the k you find: the next challenge uses it in a heat exchanger.

                 D_0 (m2/s)   E_D (eV)
    vanadium      3.1e-8       0.045
    FLiBe         the salt is stirred by its turbulent flow: its diffusivity is not a
                  D_0 and an E_D but a field, read from a file (see below)

The mesh, the velocity of the salt and its diffusivity come ready-made in the file
test_stand.bp. They were prepared beforehand from a fluid dynamics simulation of the
flow in the tube. The mesh is a 2D slice of the tube, from its axis (r = 0) to the
outside of the wall, and FESTIM is told that it is cylindrical. Each part of the mesh
carries a number, its tag:

    volumes       1   the salt
                  2   the vanadium wall
    surfaces      3   the inlet  (where the salt comes in)
                  4   the outlet (where the salt goes out)
                  5   the interface between the salt and the vanadium
            6 7 8 9   the outside of the wall, in front of bubblers 1, 2, 3 and 4

What is simplified, because this is a demonstration and not a design:
  * the measurements are made up: they come from this same model, with some noise;
  * everything that happens between the salt and the vanadium is summed up in the
    single number k. A finer model could resolve the thin layer of salt at the wall,
    add traps in the vanadium, a coating on it...

The script below has 11 steps. Reading the file, the four bubblers and the plot are
given; every FESTIM object marked None is yours to write. The lines that hand your
objects to the model are already there.

How to run:  python challenge.py        (or press the Run button in VS Code)
Until every None is replaced, running it tells you what is still to do.
Then each run takes a few seconds, tells you how far the model is from the bubblers,
and saves in this folder:
    my_permeator_fit.png    what the bubblers collected, and your model

Stuck? Each step names the FESTIM classes it needs, and you have met almost all of
them in the Fundamentals chapters. One possible answer is in solution.py.
"""

import festim as F
import io4dolfinx
from dolfinx import fem
from helpers import run_plot_and_check
from mpi4py import MPI

# ---- The number to change once the model is written -------------------------
# how easily the tritium crosses from the salt into the vanadium
k = 1e-5  # m/s   <-- a first guess, and a bad one: change it and run again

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
# Two F.Material.
#   - the FLiBe: its diffusivity is ready-made, so give it D=diffusivity instead of
#     D_0 and E_D
#   - the vanadium: D_0 and E_D of the table above
# ------------------------------- YOUR TURN -------------------------------
flibe = None

vanadium = None
# -------------------------------------------------------------------------

# ---- 4. Subdomains --------------------------------------------------------
# Two F.VolumeSubdomain (each with its id and its material) and two
# F.SurfaceSubdomain (with their id): the inlet and the outlet. The id is the tag of
# that volume or surface in the mesh: see the table of tags above.
# ------------------------------- YOUR TURN -------------------------------
salt = None

wall = None

inlet = None

outlet = None
# -------------------------------------------------------------------------

# the outside of the wall in front of each of the four bubblers (tags 6, 7, 8 and 9)
bubbler_surfaces = [F.SurfaceSubdomain(id=tag) for tag in [6, 7, 8, 9]]

my_model.subdomains = [salt, wall, inlet, outlet] + bubbler_surfaces

# ---- 5. Species and temperature -------------------------------------------
# One F.Species. It lives in both volumes: give them with subdomains=[...]
# ------------------------------- YOUR TURN -------------------------------
tritium = None
# -------------------------------------------------------------------------

my_model.species = [tritium]
my_model.temperature = 973  # K (700 C)

# ---- 6. Interface between the salt and the vanadium -----------------------
# An F.InterfaceReaction: tritium leaves the salt and enters the vanadium, with a flux
# of k * c. It needs
#     id                    the tag of the interface in the mesh
#     subdomains            [where it comes from, where it goes]
#     reactants, products   [tritium] for both: the same species on each side
#     k_plus                the rate from the salt to the vanadium: k
#     k_minus               the rate back from the vanadium to the salt: k_back
# ------------------------------- YOUR TURN -------------------------------
crossing = None
# -------------------------------------------------------------------------

my_model.interfaces = [crossing]

# ---- 7. Advection ---------------------------------------------------------
# An F.AdvectionTerm: the salt carries the tritium along the tube. It needs the
# velocity, the subdomain where the salt flows, and the species that is carried.
# ------------------------------- YOUR TURN -------------------------------
carried_by_the_salt = None
# -------------------------------------------------------------------------

my_model.drift_terms = [carried_by_the_salt]

# ---- 8. Boundary conditions -----------------------------------------------
# On the inlet, an F.FixedConcentrationBC: the salt comes in with a tritium
# concentration of inlet_concentration.
# On the outlet, an F.OutflowBC: the salt leaves with whatever tritium is left in it.
# It only needs subdomain and species.
# ------------------------------- YOUR TURN -------------------------------
comes_in = None

goes_out = None
# -------------------------------------------------------------------------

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
# An F.Settings with an absolute tolerance of 1e3 and a relative tolerance of 1e-10.
# The test stand has been running for a long time, so the model is steady state:
# transient=False
# ------------------------------- YOUR TURN -------------------------------
my_settings = None
# -------------------------------------------------------------------------

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then my_model.run()), then compares it
# with what the four bubblers collected.
run_plot_and_check(my_model)
