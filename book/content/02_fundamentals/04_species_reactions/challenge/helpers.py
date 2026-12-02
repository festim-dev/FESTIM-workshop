"""Model set-up, plotting and answer-checking for the Species and reactions challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 10e-6  # m
FINAL_TIME = 2000  # s
TRAP_DENSITY = 5e25  # traps/m3
RATES = dict(k_0=9e-17, E_k=0.39, p_0=1e13, E_p=1.2)


def _build_model():
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 501))

    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [volume, left, right]

    mobile = F.Species("H")
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=1e21, species=mobile),
        F.FixedConcentrationBC(right, value=0, species=mobile),
    ]
    model.temperature = 500
    model.settings = F.Settings(
        atol=1e10, rtol=1e-10, final_time=FINAL_TIME, stepsize=F.Stepsize(20)
    )
    return model, volume, mobile


def _run(model, mobile, trapped, reaction):
    model.species = [mobile, trapped]
    model.reactions = [reaction]
    model.initialise()
    model.run()
    profiles = []
    for species in (mobile, trapped):
        solution = species.post_processing_solution
        x = solution.function_space.mesh.geometry.x[:, 0]
        order = np.argsort(x)
        profiles.append((x[order], solution.x.array[order]))
    return profiles


# The objects the challenge script needs to write its species and reaction
_model, wall, mobile_H = _build_model()


def solve_plot_and_check(trapped_H, trapping, filename="my_result.png"):
    """Run the simulation with the given trapping reaction, save a plot, check it."""
    if trapped_H is None or trapping is None:
        raise SystemExit("Not yet! Replace every 'None' in the YOUR TURN block and run again.")
    if not isinstance(trapped_H, F.Species):
        raise SystemExit("Almost there: trapped_H must be an F.Species.")
    if trapped_H.mobile:
        raise SystemExit(
            "Almost there: trapped hydrogen is stuck in its trap, so that species "
            "must not be mobile."
        )
    if not isinstance(trapping, F.ArrheniusReaction):
        raise SystemExit("Almost there: trapping must be an F.ArrheniusReaction.")

    (x, c_mobile), (_, c_trapped) = _run(_model, mobile_H, trapped_H, trapping)

    # the expected answer, on a separate copy of the model
    ref_model, ref_volume, ref_mobile = _build_model()
    ref_model.show_progress_bar = False
    ref_trapped = F.Species("trapped_H", mobile=False)
    ref_empty = F.ImplicitSpecies(n=TRAP_DENSITY, others=[ref_trapped])
    ref_reaction = F.ArrheniusReaction(
        reactant=[ref_mobile, ref_empty], product=[ref_trapped], volume=ref_volume, **RATES
    )
    (x_ref, ref_c_mobile), (_, ref_c_trapped) = _run(
        ref_model, ref_mobile, ref_trapped, ref_reaction
    )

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
