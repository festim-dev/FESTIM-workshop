"""Model set-up, plotting and answer-checking for the Temperature challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 10e-6  # m
FINAL_TIME = 250  # s
T_START = 300  # K
HEATING_RATE = 2  # K/s


def _run(temperature, show_progress_bar=True):
    """Heat a hydrogen-loaded tungsten sample and record what comes out of it."""
    model = F.HydrogenTransportProblem()
    model.show_progress_bar = show_progress_bar
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 201))

    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [volume, left, right]

    mobile = F.Species("H")
    trapped = F.Species("trapped_H", mobile=False)
    empty = F.ImplicitSpecies(n=5e25, others=[trapped])
    model.species = [mobile, trapped]
    model.reactions = [
        F.ArrheniusReaction(
            reactant=[mobile, empty],
            product=[trapped],
            k_0=9e-17,
            E_k=0.39,
            p_0=1e13,
            E_p=1.2,
            volume=volume,
        )
    ]
    # the sample starts with its traps partly full and no mobile hydrogen
    model.initial_conditions = [F.InitialConcentration(value=2e25, species=trapped, volume=volume)]
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=0, species=mobile),
        F.FixedConcentrationBC(right, value=0, species=mobile),
    ]

    model.temperature = temperature

    flux_left = F.SurfaceFlux(field=mobile, surface=left)
    flux_right = F.SurfaceFlux(field=mobile, surface=right)
    model.exports = [flux_left, flux_right]
    model.settings = F.Settings(
        atol=1e10, rtol=1e-10, final_time=FINAL_TIME, stepsize=F.Stepsize(1)
    )
    model.initialise()
    model.run()

    time = np.array(flux_left.t)
    desorption = np.abs(np.array(flux_left.data)) + np.abs(np.array(flux_right.data))
    return time, desorption


def solve_plot_and_check(temperature, filename="my_result.png"):
    """Run the heating experiment with the given temperature, save a plot, check it."""
    if temperature is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")

    time, desorption = _run(temperature)
    ref_time, ref_desorption = _run(
        lambda t: T_START + HEATING_RATE * t, show_progress_bar=False
    )

    _plot(time, desorption, ref_time, ref_desorption, filename)

    if np.allclose(desorption, ref_desorption, rtol=0.02, atol=1e-3 * ref_desorption.max()):
        print("Well done! Heating the sample shakes the hydrogen out of its traps.")
        return
    print("Almost there:")
    if not callable(temperature):
        print(
            f"  - your temperature is always {temperature}, but the sample is being "
            "heated: it must change with the time t"
        )
    else:
        print("  - the hydrogen is not coming out when it should")
    print(
        f"  - the temperature should be {T_START} K at t = 0 and go up by "
        f"{HEATING_RATE} K every second (so {T_START + HEATING_RATE * 100} K at t = 100 s)"
    )


def _plot(time, desorption, ref_time, ref_desorption, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(time, desorption, linewidth=2, label="your result")
    ax.plot(ref_time, ref_desorption, "k--", alpha=0.7, label="expected")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hydrogen leaving the sample (H/m$^2$/s)")
    ax.set_xlim(0, FINAL_TIME)
    ax.legend()

    top = ax.secondary_xaxis(
        "top",
        functions=(lambda t: T_START + HEATING_RATE * t, lambda T: (T - T_START) / HEATING_RATE),
    )
    top.set_xlabel("Temperature the sample should be at (K)")

    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
