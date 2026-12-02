"""Model set-up, plotting and answer-checking for the Stepsize challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 1e-3  # m
FINAL_TIME = 1000  # s
PULSE_START, PULSE_END = 300, 320  # s
FIRST_STEP = 1  # s
BIGGEST_STEP = 50  # s
MOST_STEPS = 100


def _pulse(t):
    # FESTIM evaluates the source at the END of each time step. The start is excluded so
    # that the step which lands on PULSE_START (and covers the time before it) stays off.
    return 1e20 if PULSE_START < t <= PULSE_END else 0.0


def _run(stepsize, show_progress_bar=True):
    """A wall that receives one short burst of hydrogen; record how much it holds."""
    model = F.HydrogenTransportProblem()
    model.show_progress_bar = show_progress_bar
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 201))

    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [volume, left, right]

    hydrogen = F.Species("H")
    model.species = [hydrogen]
    model.sources = [F.ParticleSource(value=_pulse, species=hydrogen, volume=volume)]
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=0, species=hydrogen),
        F.FixedConcentrationBC(right, value=0, species=hydrogen),
    ]
    model.temperature = 600

    inventory = F.TotalVolume(field=hydrogen, volume=volume)
    model.exports = [inventory]
    model.settings = F.Settings(atol=1e8, rtol=1e-10, final_time=FINAL_TIME, stepsize=stepsize)
    model.initialise()
    model.run()
    return np.array(inventory.t), np.array(inventory.data)


def solve_plot_and_check(my_stepsize, filename="my_result.png"):
    """Run the simulation with the given stepsize, save a plot, check it."""
    if my_stepsize is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(my_stepsize, F.Stepsize):
        raise SystemExit("Almost there: my_stepsize must be an F.Stepsize.")

    t, inventory = _run(my_stepsize)
    t_fine, inventory_fine = _run(F.Stepsize(1), show_progress_bar=False)

    _plot(t, inventory, t_fine, inventory_fine, filename)

    steps = np.diff(np.concatenate([[0], t]))
    problems = []
    if not np.isclose(steps[0], FIRST_STEP):
        problems.append(f"the first time step is {steps[0]:g} s, it should be {FIRST_STEP} s")
    if steps.max() > BIGGEST_STEP * 1.001:
        problems.append(
            f"the biggest time step is {steps.max():.0f} s, it must not go above {BIGGEST_STEP} s"
        )
    for name, moment in (("start", PULSE_START), ("end", PULSE_END)):
        if not np.isclose(t, moment, atol=1e-6).any():
            problems.append(
                f"the simulation steps over the {name} of the pulse (t = {moment} s) "
                "without stopping exactly on it"
            )
    if len(t) > MOST_STEPS:
        problems.append(
            f"the simulation took {len(t)} time steps, which is more than {MOST_STEPS}: "
            "let the steps grow when nothing is happening"
        )

    if problems:
        print("Almost there:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print(
            f"Well done! {len(t)} time steps instead of {len(t_fine)}, "
            "and the pulse is not missed."
        )


def _plot(t, inventory, t_fine, inventory_fine, filename):
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for ax in axs:
        ax.axvspan(PULSE_START, PULSE_END, color="tab:orange", alpha=0.3, label="plasma pulse")

    axs[0].plot(t_fine, inventory_fine, "k--", alpha=0.7, label=f"{len(t_fine)} tiny time steps")
    axs[0].plot(t, inventory, marker="o", markersize=4, label=f"your {len(t)} time steps")
    axs[0].set_ylabel("Hydrogen in the wall (H/m$^2$)")
    axs[0].legend()

    axs[1].plot(t, np.diff(np.concatenate([[0], t])), marker="o", markersize=4, label="your time steps")
    axs[1].axhline(BIGGEST_STEP, color="grey", linestyle=":", label="biggest step allowed")
    axs[1].set_ylabel("Size of the time step (s)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_xlim(0, FINAL_TIME)
    axs[1].legend()

    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
