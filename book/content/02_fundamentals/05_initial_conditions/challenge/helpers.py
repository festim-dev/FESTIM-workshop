"""Model set-up, plotting and answer-checking for the Initial conditions challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 1e-3  # m
FINAL_TIME = 300  # s
H_START = 2e22  # H/m3, the same everywhere
D_START_RIGHT = 1e22  # D/m3 at the right surface, rising in a straight line from zero


def _build_model():
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 401))

    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [volume, left, right]

    hydrogen = F.Species("H")
    deuterium = F.Species("D")
    model.species = [hydrogen, deuterium]
    # both surfaces face a vacuum, so the gas leaks out of both sides
    model.boundary_conditions = [
        F.FixedConcentrationBC(surface, value=0, species=species)
        for surface in (left, right)
        for species in (hydrogen, deuterium)
    ]
    model.temperature = 600
    model.settings = F.Settings(
        atol=1e10, rtol=1e-10, final_time=FINAL_TIME, stepsize=F.Stepsize(3)
    )
    return model, volume, hydrogen, deuterium


def _run(model, species_list):
    model.initialise()
    model.run()
    profiles = []
    for species in species_list:
        solution = species.post_processing_solution
        x = solution.function_space.mesh.geometry.x[:, 0]
        order = np.argsort(x)
        profiles.append((x[order], solution.x.array[order]))
    return profiles


# The objects the challenge script needs to write its initial conditions
_model, wall, H, D = _build_model()


def solve_plot_and_check(initial_conditions, filename="my_result.png"):
    """Run the simulation from the given initial conditions, save a plot, check it."""
    if initial_conditions is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(initial_conditions, (list, tuple)):
        raise SystemExit(
            "Almost there: initial_conditions must be a list, like [first_ic, second_ic]."
        )

    _model.initial_conditions = list(initial_conditions)
    (x, c_H), (_, c_D) = _run(_model, [H, D])

    # the expected answer, on a separate copy of the model
    ref_model, ref_volume, ref_H, ref_D = _build_model()
    ref_model.show_progress_bar = False
    ref_model.initial_conditions = [
        F.InitialConcentration(value=H_START, species=ref_H, volume=ref_volume),
        F.InitialConcentration(
            value=lambda x: D_START_RIGHT * x[0] / THICKNESS, species=ref_D, volume=ref_volume
        ),
    ]
    (x_ref, ref_c_H), (_, ref_c_D) = _run(ref_model, [ref_H, ref_D])

    _plot(x, c_H, c_D, x_ref, ref_c_H, ref_c_D, filename)

    ok_H = np.allclose(c_H, ref_c_H, rtol=0.02, atol=1e-3 * H_START)
    ok_D = np.allclose(c_D, ref_c_D, rtol=0.02, atol=1e-3 * D_START_RIGHT)
    if ok_H and ok_D:
        print("Well done! Both gases start where they should and leak out of the wall.")
        return
    print("Almost there:")
    if not ok_H:
        print(f"  - hydrogen should start at {H_START:.0e} everywhere in the wall")
    if not ok_D:
        print(
            f"  - deuterium should start at zero on the left and rise in a straight line "
            f"to {D_START_RIGHT:.0e} on the right (the wall is {THICKNESS} m thick)"
        )


def _plot(x, c_H, c_D, x_ref, ref_c_H, ref_c_D, filename):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    start = {
        "Hydrogen": np.full_like(x_ref, H_START),
        "Deuterium": D_START_RIGHT * x_ref / THICKNESS,
    }
    results = {"Hydrogen": (c_H, ref_c_H), "Deuterium": (c_D, ref_c_D)}
    for ax, (name, (c, c_ref)) in zip(axs, results.items()):
        ax.plot(x_ref * 1e3, start[name], color="grey", linestyle=":", label="where it should start")
        ax.plot(x * 1e3, c, linewidth=2, label=f"your result after {FINAL_TIME} s")
        ax.plot(x_ref * 1e3, c_ref, "k--", alpha=0.7, label=f"expected after {FINAL_TIME} s")
        ax.set_title(name)
        ax.set_xlabel("Position (mm)")
        ax.set_xlim(0, THICKNESS * 1e3)
        ax.legend()
    axs[0].set_ylabel("Concentration (atoms/m$^3$)")
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
