"""Model set-up, plotting and answer-checking for the Settings challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 0.2e-3  # m
FINAL_TIME = 400  # s
STEPSIZE = 5  # s
ATOL = 1e8
RTOL = 1e-10



def _run(model):
    """Run a finished model and return what its detector (the first export) recorded."""
    flux = model.exports[0]
    model.initialise()
    model.run()
    return np.array(flux.t), np.array(flux.data)


def _reference(settings):
    """The same model as the challenge script, with the given settings."""
    model = F.HydrogenTransportProblem()
    model.show_progress_bar = False
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 201))
    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    wall = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [wall, left, right]

    hydrogen = F.Species("H")
    model.species = [hydrogen]
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=1e20, species=hydrogen),
        F.FixedConcentrationBC(right, value=0, species=hydrogen),
    ]
    model.temperature = 600
    model.exports = [F.SurfaceFlux(field=hydrogen, surface=right)]
    model.settings = settings
    return _run(model)


def run_plot_and_check(model, filename="my_result.png"):
    """Run the model with its settings, save a plot, check the settings."""
    my_settings = model.settings
    if my_settings is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(my_settings, F.Settings):
        raise SystemExit("Almost there: my_settings must be an F.Settings.")
    if my_settings.transient and my_settings.final_time is None:
        raise SystemExit(
            "Almost there: FESTIM needs to know when to stop. How long does the "
            "experiment last?"
        )
    if my_settings.transient and my_settings.stepsize is None:
        raise SystemExit(
            "Almost there: FESTIM needs to know how big its time steps are. How often "
            "does the detector take a reading?"
        )

    t, flux = _run(model)
    t_ref, flux_ref = _reference(
        F.Settings(atol=ATOL, rtol=RTOL, final_time=FINAL_TIME, stepsize=STEPSIZE)
    )
    steady = _reference(F.Settings(atol=ATOL, rtol=RTOL, transient=False))[1][-1]

    _plot(t, flux, t_ref, flux_ref, steady, filename)

    problems = []
    if not my_settings.transient:
        problems.append(
            "this ran as a steady-state simulation, which only gives the end result "
            "(the single dot in the plot). The detector needs the whole story over time"
        )
    else:
        if not np.isclose(t[-1], FINAL_TIME):
            problems.append(
                f"the simulation stopped at {t[-1]:g} s, the experiment lasts {FINAL_TIME} s"
            )
        if len(t) != len(t_ref):
            problems.append(
                f"the simulation took {len(t)} time steps, a reading every {STEPSIZE} s "
                f"would be {len(t_ref)}"
            )
    if not np.isclose(my_settings.atol, ATOL) or not np.isclose(my_settings.rtol, RTOL):
        problems.append(f"the tolerances should be atol = {ATOL:.0e} and rtol = {RTOL:.0e}")

    if problems:
        print("Almost there:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("Well done! The flux rises and settles at the steady-state value.")


def _plot(t, flux, t_ref, flux_ref, steady, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(steady, color="grey", linestyle=":", label="steady state (the end result)")
    ax.plot(t, flux, marker="o", markersize=3, linewidth=2, label="your result")
    ax.plot(t_ref, flux_ref, "k--", alpha=0.7, label="expected")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Flux out of the back (H/m$^2$/s)")
    ax.set_xlim(-5, FINAL_TIME * 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
