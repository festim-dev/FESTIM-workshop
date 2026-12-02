"""
GOING FURTHER - The same tank at different temperatures
=======================================================

challenge.py keeps the tank at 550 C. What if it is kept colder, or hotter?

Diffusion and solubility both depend strongly on the temperature, so the answer changes
a lot. This script runs the model of solution.py five times, from just above the
melting point of FLiBe (459 C) up to 800 C, and compares the five tritium balances.

The model is the one of solution.py, put inside a function so that it can be built
again for each temperature. Only one line of it uses the temperature.

How to run:  python solution_temperature_sweep.py
It takes about a minute and a half, and writes expected_balance_vs_temperature.png
next to this file.
"""

import dolfinx
import festim as F
import numpy as np
from helpers import plot_temperature_sweep, run_balance
from mpi4py import MPI

day = 24 * 3600  # s
half_life = 12.32 * 365.25 * day  # s
decay_constant = np.log(2) / half_life  # 1/s

# 1 g of tritium, spread evenly through the salt (T/m3)
atoms_per_gram = 6.022e23 / 3.016
initial_concentration = 1.0 * atoms_per_gram / (1.0 * 1.0)


def tank_model(temperature):
    """The model of solution.py, for a tank kept at this temperature (in kelvin)."""
    my_model = F.HydrogenTransportProblemDiscontinuous()

    mesh_data = dolfinx.io.gmsh.read_from_msh("tank.msh", MPI.COMM_WORLD, gdim=2)
    my_model.mesh = F.Mesh(mesh_data.mesh)
    my_model.volume_meshtags = mesh_data.cell_tags
    my_model.facet_meshtags = mesh_data.facet_tags

    flibe = F.Material(
        D_0=9.3e-7, E_D=0.435, K_S_0=4.76e22, E_K_S=0.363, solubility_law="henry"
    )
    steel = F.Material(
        D_0=3.7e-7, E_D=0.538, K_S_0=4.94e23, E_K_S=0.136, solubility_law="sievert"
    )

    steel_volume = F.VolumeSubdomain(id=1, material=steel)
    salt_volume = F.VolumeSubdomain(id=2, material=flibe)
    outside = F.SurfaceSubdomain(id=3)
    my_model.subdomains = [steel_volume, salt_volume, outside]

    my_model.interfaces = [
        F.Interface(
            id=4, subdomains=[steel_volume, salt_volume], method=F.InterfaceMethod.nitsche
        )
    ]

    tritium = F.Species("T", subdomains=[steel_volume, salt_volume])
    my_model.species = [tritium]

    # the only line that changes from one run to the next
    my_model.temperature = temperature

    my_model.initial_conditions = [
        F.InitialConcentration(
            value=initial_concentration, volume=salt_volume, species=tritium
        )
    ]
    my_model.reactions = [
        F.ArrheniusReaction(
            reactant=[tritium], product=[], k_0=decay_constant, E_k=0, volume=salt_volume
        ),
        F.ArrheniusReaction(
            reactant=[tritium], product=[], k_0=decay_constant, E_k=0, volume=steel_volume
        ),
    ]
    my_model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=outside, value=0, species=tritium)
    ]
    my_model.exports = [
        F.TotalVolume(field=tritium, volume=salt_volume),
        F.TotalVolume(field=tritium, volume=steel_volume),
        F.SurfaceFlux(field=tritium, surface=outside),
    ]
    my_model.settings = F.Settings(
        atol=1e10, rtol=1e-10, final_time=365 * day, stepsize=day
    )
    return my_model


# from just above the melting point of FLiBe (459 C) to 800 C
temperatures_in_celsius = [460, 550, 650, 725, 800]

results = {}
for celsius in temperatures_in_celsius:
    my_model = tank_model(temperature=celsius + 273.15)
    results[celsius] = run_balance(my_model, celsius)

plot_temperature_sweep(results, prefix="expected")
