"""
APPLICATION CHALLENGE 3 - Tritium in a heat exchanger
=====================================================

The hot FLiBe that leaves a breeding blanket carries tritium. It gives its heat to a
second loop, of nitrate salt, through the vanadium wall of a heat exchanger. Tritium can
cross that wall too, and whatever gets into the nitrate salt leaves the plant's
tritium systems with it. The numbers an engineer wants are therefore:

        how much tritium leaves through the outlet of the nitrate salt?
        how much tritium does the vanadium wall hold?

   outlet <- |   nitrate salt (4 mm high), comes in clean   <----  | <- inlet
             +------------ interface vanadium / nitrate --------------+
             |   vanadium wall (1 mm thick)                           |
             +------------ interface FLiBe / vanadium ----------------+
    inlet -> |   FLiBe (4 mm high), with tritium            ---->  | -> outlet
             <-------------------- 20 cm long --------------------->

The tritium crosses each interface with a flux of k * c, where c is the concentration
on the side it comes from:

    from the FLiBe to the vanadium          k = the value you measured on the test stand
                                            of challenge 2 (same salt, same vanadium)
    back from the vanadium to the FLiBe     k_back = 2.2e-7 m/s, as on the test stand
    from the vanadium to the nitrate salt   k_nitrate = 1e-6 m/s

The flow and the heat transfer have been computed beforehand with a fluid dynamics
code: the FLiBe comes in at 700 C and flows to the right, the nitrate salt comes in at
500 C and flows to the left. You are given the two fields that FESTIM needs: the
velocity of the two salts, and the temperature. The hotter it is, the faster tritium
moves.

                   D_0 (m2/s)   E_D (eV)
    FLiBe           9.3e-7       0.435
    vanadium        3.1e-8       0.045
    nitrate salt    2e-7         0.3

The mesh, the velocity and the temperature come ready-made in the file
heat_exchanger.bp. Each part of the mesh carries a number, its tag:

    volumes       1   the FLiBe
                  2   the vanadium wall
                  3   the nitrate salt
    surfaces      4   the inlet of the FLiBe
                  5   the outlet of the FLiBe
                  6   the inlet of the nitrate salt
                  7   the outlet of the nitrate salt
    interfaces    8   between the FLiBe and the vanadium
                  9   between the vanadium and the nitrate salt

The model is a 2D slice of the exchanger, so every quantity is per metre of depth.
This is a demonstration of the method, not a design: one flat channel on each side, a
slow smooth flow, and made-up numbers for the nitrate salt. Each of these could be
refined.

Your task: build the FESTIM model, one step at a time. The script below has 11 steps.
Reading the file and the plots are given; every FESTIM object marked None is yours to
write. The lines that hand your objects to the model are already there.

How to run:  python challenge.py        (or press the Run button in VS Code)
Until every None is replaced, running it tells you what is still to do.
When the model is complete it runs for a few seconds, prints where the tritium goes,
and saves, in this folder:
    my_flow_fields.png        the temperature and the velocity that were given
    my_tritium_map.png        the tritium concentration in the two salts and the vanadium
    my_summary.png            where the tritium goes: the two numbers the engineer
                              asked for

Stuck? Each step names the FESTIM classes it needs, and you have met them in the
Fundamentals chapters and in challenge 2. One possible answer is in solution.py.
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

# how easily the tritium crosses from the FLiBe into the vanadium (m/s): the value you
# found on the test stand of challenge 2. If you did not get that far, it is about
# 2.2e-4.
# ------------------------------- YOUR TURN -------------------------------
k = None
# -------------------------------------------------------------------------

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
# Three F.Material, with the D_0 and E_D of the table above
# ------------------------------- YOUR TURN -------------------------------
flibe = None

vanadium = None

nitrate_salt = None
# -------------------------------------------------------------------------

# ---- 4. Subdomains --------------------------------------------------------
# Three F.VolumeSubdomain (each with its id and its material) and four
# F.SurfaceSubdomain (with their id). The id is the tag of that volume or surface in
# the mesh: see the table of tags above.
# ------------------------------- YOUR TURN -------------------------------
flibe_volume = None

vanadium_volume = None

nitrate_volume = None

flibe_inlet = None

flibe_outlet = None

nitrate_inlet = None

nitrate_outlet = None
# -------------------------------------------------------------------------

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
# One F.Species. It lives in the three volumes: give them with subdomains=[...]
# ------------------------------- YOUR TURN -------------------------------
tritium = None
# -------------------------------------------------------------------------

my_model.species = [tritium]

# ---- 6. Interfaces --------------------------------------------------------
# Two F.InterfaceReaction, as on the test stand: the tritium leaves one side and enters
# the other, with a flux of k * c. Each one needs
#     id                    the tag of the interface in the mesh
#     subdomains            [where it comes from, where it goes]
#     reactants, products   [tritium] for both: the same species on each side
#     k_plus                the rate: k from the FLiBe to the vanadium,
#                                     k_nitrate from the vanadium to the nitrate salt
#     k_minus               the rate back: k_back from the vanadium to the FLiBe,
#                           0 from the nitrate salt (it keeps the tritium)
# ------------------------------- YOUR TURN -------------------------------
flibe_to_vanadium = None

vanadium_to_nitrate = None
# -------------------------------------------------------------------------

my_model.interfaces = [flibe_to_vanadium, vanadium_to_nitrate]

# ---- 7. Advection ---------------------------------------------------------
# Two F.AdvectionTerm, one for each salt: the salt carries the tritium along with it.
# Each one needs the velocity (the same field for both: it knows which way each salt
# flows), the subdomain where that salt flows, and the species that is carried.
# ------------------------------- YOUR TURN -------------------------------
carried_by_flibe = None

carried_by_nitrate = None
# -------------------------------------------------------------------------

my_model.drift_terms = [carried_by_flibe, carried_by_nitrate]

# ---- 8. Boundary conditions -----------------------------------------------
# Two F.FixedConcentrationBC:
#   - on the inlet of the FLiBe: it arrives with a concentration of inlet_concentration
#   - on the inlet of the nitrate salt: it arrives clean (value=0)
# Two F.OutflowBC, one on each outlet: the salt leaves and takes its tritium with it.
# An F.OutflowBC only needs subdomain and species.
# ------------------------------- YOUR TURN -------------------------------
flibe_comes_in = None

nitrate_comes_in = None

flibe_leaves = None

nitrate_leaves = None
# -------------------------------------------------------------------------

my_model.boundary_conditions = [
    flibe_comes_in,
    nitrate_comes_in,
    flibe_leaves,
    nitrate_leaves,
]

# ---- 9. Exports -----------------------------------------------------------
# Three F.SurfaceFlux: the tritium that comes in through the inlet of the FLiBe, the
# tritium that leaves through the outlet of the FLiBe, and the one the engineer asked
# for: the tritium that leaves through the outlet of the nitrate salt.
# One F.TotalVolume: the tritium held in the vanadium wall.
# ------------------------------- YOUR TURN -------------------------------
tritium_in = None

tritium_out_with_flibe = None

tritium_out_with_nitrate = None

tritium_in_vanadium = None
# -------------------------------------------------------------------------

my_model.exports = [
    tritium_in,
    tritium_out_with_flibe,
    tritium_out_with_nitrate,
    tritium_in_vanadium,
]

# ---- 10. Settings ---------------------------------------------------------
# An F.Settings with an absolute tolerance of 1e10 and a relative tolerance of 1e-10.
# Only what the exchanger settles to is wanted, with no time steps: transient=False
# ------------------------------- YOUR TURN -------------------------------
my_settings = None
# -------------------------------------------------------------------------

my_model.settings = my_settings

# ---- 11. Run --------------------------------------------------------------
# This runs the model (my_model.initialise(), then my_model.run()), prints where the
# tritium goes and makes the figures.
run_plot_and_check(my_model)
