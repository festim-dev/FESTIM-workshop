"""Model set-up, plotting and answer-checking for the Boundary conditions challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 0.5e-3  # m
FINAL_TIME = 200  # s
FLUX_RATE = 1e17  # H/m2/s per second: the incoming flux is FLUX_RATE * t



def _profile(species):
    solution = species.post_processing_solution
    x = solution.function_space.mesh.geometry.x[:, 0]
    order = np.argsort(x)
    return x[order], solution.x.array[order]


def _surfaces(model):
    """The surfaces written in the challenge script, from left to right."""
    surfaces = [s for s in model.subdomains if isinstance(s, F.SurfaceSubdomain1D)]
    return sorted(surfaces, key=lambda s: s.x)


def _finish_and_run(model):
    """Add the parts of the script covered in later chapters, then run it."""
    model.temperature = 600
    model.settings = F.Settings(
        atol=1e8, rtol=1e-10, final_time=FINAL_TIME, stepsize=F.Stepsize(2)
    )
    model.initialise()
    model.run()
    return _profile(model.species[0])


def _reference():
    """The expected answer, on a separate model built like the challenge script."""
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
        F.ParticleFluxBC(subdomain=left, value=lambda t: FLUX_RATE * t, species=hydrogen),
        F.FixedConcentrationBC(subdomain=right, value=0, species=hydrogen),
    ]
    return _finish_and_run(model)


def finish_solve_plot_and_check(model, filename="my_result.png"):
    """Finish the model, run it with its boundary conditions, save a plot, check it."""
    boundary_conditions = model.boundary_conditions
    if boundary_conditions is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(boundary_conditions, (list, tuple)):
        raise SystemExit(
            "Almost there: boundary_conditions must be a list, like [first_bc, second_bc]."
        )

    left_surface, right_surface = _surfaces(model)
    x, c = _finish_and_run(model)
    x_ref, c_ref = _reference()

    _plot(x, c, x_ref, c_ref, filename)
    _check(boundary_conditions, left_surface, right_surface, c, c_ref)


def _plot(x, c, x_ref, c_ref, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x * 1e3, c, linewidth=2, label="FESTIM with your boundary conditions")
    ax.plot(x_ref * 1e3, c_ref, "k--", alpha=0.7, label="expected")
    ax.set_title(f"Hydrogen in the wall after {FINAL_TIME} s")
    ax.set_xlabel("Position (mm)")
    ax.set_ylabel("Hydrogen concentration (H/m$^3$)")
    ax.set_xlim(0, THICKNESS * 1e3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


def _check(boundary_conditions, left_surface, right_surface, c, c_ref):
    if np.allclose(c, c_ref, rtol=0.02, atol=1e-3 * c_ref.max()):
        print("Well done! Hydrogen comes in on the left and is removed on the right.")
        return

    print("Almost there:")
    on_left = [bc for bc in boundary_conditions if bc.subdomain is left_surface]
    on_right = [bc for bc in boundary_conditions if bc.subdomain is right_surface]
    if not any(isinstance(bc, F.ParticleFluxBC) for bc in on_left):
        print("  - the left surface needs a particle flux boundary condition")
    elif not np.isclose(c[0], c_ref[0], rtol=0.02):
        print(
            f"  - the concentration at the left surface is {c[0]:.2e}, it should be "
            f"{c_ref[0]:.2e}: is the flux {FLUX_RATE:.0e} multiplied by the time?"
        )
    if not any(isinstance(bc, F.FixedConcentrationBC) for bc in on_right):
        print("  - the right surface needs a fixed concentration boundary condition")
    elif abs(c[-1]) > 1e-3 * c_ref.max():
        print("  - the concentration at the right surface should be zero")
