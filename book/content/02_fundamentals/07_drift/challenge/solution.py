"""
SOLUTION 7 - Drift terms
========================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
import numpy as np
from helpers import finish_solve_plot_and_check

my_model = F.HydrogenTransportProblem()

# ---- Mesh (chapter 1) ---------------------------------------------------
my_model.mesh = F.Mesh1D(np.linspace(0, 1e-3, 201))

# ---- Materials and subdomains (chapter 2) -------------------------------
material = F.Material(D_0=1e-7, E_D=0.2)
wall = F.VolumeSubdomain1D(id=1, borders=[0, 1e-3], material=material)
my_model.subdomains = [wall]  # no surfaces: nothing can get in or out

# ---- Species (chapter 4) ------------------------------------------------
H = F.Species("H")
my_model.species = [H]

# ---- Initial conditions (chapter 5) -------------------------------------
# the hydrogen starts spread evenly through the wall
my_model.initial_conditions = [F.InitialConcentration(value=1, species=H, volume=wall)]

# ---- Temperature (chapter 6) --------------------------------------------
# 500 K on the left, rising in a straight line to 1000 K on the right
my_model.temperature = lambda x: 500 + 500 * x[0] / 1e-3

# ---- Drift terms (this chapter) -----------------------------------------
def potential(x):
    # the electric potential in the wall: 0.1 V on the left, falling to 0 V on the right
    return 0.1 * (1 - x[0] / 1e-3)


# Drift caused by the temperature gradient
soret = F.SoretTerm(species=H, Q_star=0.2, subdomain=wall)

# Drift caused by the electric field
electric = F.ElectromigrationTerm(species=H, charge=1, potential=potential, subdomain=wall)

# Several drift terms simply go in the same list
drift_terms = [soret, electric]
my_model.drift_terms = drift_terms

# ---- The rest of the script (later chapters) ----------------------------
# The settings are added for you, then the model is run, plotted and checked.
finish_solve_plot_and_check(my_model, filename="expected_result.png")
