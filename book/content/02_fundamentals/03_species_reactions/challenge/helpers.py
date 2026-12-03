"""Model set-up, plotting and answer-checking for the Species and reactions challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import sys

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 10e-6  # m
FINAL_TIME = 2000  # s
TRAP_DENSITY = 5e25  # traps/m3
RATES = dict(k_0=9e-17, E_k=0.39, p_0=1e13, E_p=1.2)



def _friendly_not_yet(exc_type, exc, traceback):
    """Replace the traceback with a friendly message while the YOUR TURN block is unfinished.

    FESTIM refuses a model whose species are still None, which would otherwise stop the
    challenge script with a traceback before it reaches the checker.
    """
    main = vars(sys.modules["__main__"])
    names = ("mobile_H", "trapped_H", "empty_traps", "trapping")
    if any(name in main and main[name] is None for name in names):
        print("Not yet! Replace every 'None' in the YOUR TURN block and run again.")
    else:
        sys.__excepthook__(exc_type, exc, traceback)


sys.excepthook = _friendly_not_yet


def _profile(species):
    solution = species.post_processing_solution
    x = solution.function_space.mesh.geometry.x[:, 0]
    order = np.argsort(x)
    return x[order], solution.x.array[order]


def _add_boundary_conditions(model):
    """Hydrogen is held at a fixed concentration on the left surface and at zero on the right."""
    surfaces = [s for s in model.subdomains if isinstance(s, F.SurfaceSubdomain1D)]
    left, right = sorted(surfaces, key=lambda s: s.x)
    mobile = model.species[0]
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=1e21, species=mobile),
        F.FixedConcentrationBC(right, value=0, species=mobile),
    ]


def _finish_and_run(model):
    """Add the parts of the script covered in later chapters, then run it."""
    _add_boundary_conditions(model)
    model.temperature = 500
    model.settings = F.Settings(
        atol=1e10, rtol=1e-10, final_time=FINAL_TIME, stepsize=F.Stepsize(20)
    )
    model.initialise()
    model.run()
    return [_profile(species) for species in model.species]


def _reference():
    """The expected answer, on a separate model built like the challenge script."""
    model = F.HydrogenTransportProblem()
    model.show_progress_bar = False
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 501))
    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    wall = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [wall, left, right]

    mobile = F.Species("H")
    trapped = F.Species("trapped_H", mobile=False)
    empty = F.ImplicitSpecies(n=TRAP_DENSITY, others=[trapped])
    model.species = [mobile, trapped]
    model.reactions = [
        F.ArrheniusReaction(reactant=[mobile, empty], product=[trapped], volume=wall, **RATES)
    ]
    return _finish_and_run(model)


def finish_solve_plot_and_check(model, filename="my_result.png"):
    """Finish the model, run it with its trapping reaction, save a plot, check it."""
    mobile_H, trapped_H = model.species
    trapping = model.reactions[0] if model.reactions else None
    if trapping is None:
        raise SystemExit("Not yet! Replace every 'None' in the YOUR TURN block and run again.")
    if not mobile_H.mobile:
        raise SystemExit(
            "Almost there: the mobile hydrogen is the one that diffuses, so that "
            "species must be mobile."
        )
    if trapped_H.mobile:
        raise SystemExit(
            "Almost there: trapped hydrogen is stuck in its trap, so that species "
            "must not be mobile."
        )
    if not isinstance(trapping, F.ArrheniusReaction):
        raise SystemExit("Almost there: trapping must be an F.ArrheniusReaction.")

    (x, c_mobile), (_, c_trapped) = _finish_and_run(model)
    (x_ref, ref_c_mobile), (_, ref_c_trapped) = _reference()

    _plot(x, c_mobile, c_trapped, x_ref, ref_c_mobile, ref_c_trapped, filename)

    if np.allclose(c_trapped, ref_c_trapped, rtol=0.02, atol=1e-3 * ref_c_trapped.max()):
        print("Well done! The traps fill up behind the hydrogen front, as expected.")
    else:
        print("Almost there: the trapped hydrogen does not match the expected curve.")
        print("  - check the four rate numbers and the number of traps")
        print("  - the reaction is  mobile H + empty trap <--> trapped H")
        print(f"  - most trapped H at any point: yours {c_trapped.max():.2e}, "
              f"expected {ref_c_trapped.max():.2e}")


def _plot(x, c_mobile, c_trapped, x_ref, ref_c_mobile, ref_c_trapped, filename):
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    axs[0].plot(x * 1e6, c_mobile, linewidth=2, label="your result")
    axs[0].plot(x_ref * 1e6, ref_c_mobile, "k--", alpha=0.7, label="expected")
    axs[0].set_ylabel("Mobile H (H/m$^3$)")
    axs[0].set_title(f"Hydrogen in the wall after {FINAL_TIME} s")
    axs[0].legend()

    axs[1].plot(x * 1e6, c_trapped, linewidth=2, color="tab:red", label="your result")
    axs[1].plot(x_ref * 1e6, ref_c_trapped, "k--", alpha=0.7, label="expected")
    axs[1].axhline(TRAP_DENSITY, color="grey", linestyle=":", label="number of traps")
    axs[1].set_ylabel("Trapped H (H/m$^3$)")
    axs[1].set_xlabel("Position (µm)")
    axs[1].set_xlim(0, THICKNESS * 1e6)
    axs[1].legend()

    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
