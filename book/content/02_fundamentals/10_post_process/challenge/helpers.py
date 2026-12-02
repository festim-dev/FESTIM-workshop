"""Model set-up, plotting and answer-checking for the Post-processing challenge.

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


def _build_model():
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 201))

    tungsten = F.Material(D_0=4.1e-7, E_D=0.39)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=tungsten)
    front = F.SurfaceSubdomain1D(id=1, x=0)
    back = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [volume, front, back]

    hydrogen = F.Species("H")
    model.species = [hydrogen]
    model.boundary_conditions = [
        F.FixedConcentrationBC(front, value=1e20, species=hydrogen),
        F.FixedConcentrationBC(back, value=0, species=hydrogen),
    ]
    model.temperature = 600
    model.settings = F.Settings(
        atol=1e8, rtol=1e-10, final_time=FINAL_TIME, stepsize=F.Stepsize(2)
    )
    return model, volume, front, back, hydrogen


def _run(model, exports):
    model.exports = exports
    model.initialise()
    model.run()
    return [(np.array(export.t), np.array(export.data)) for export in exports]


# The objects the challenge script needs to write its exports
_model, wall, front_surface, back_surface, H = _build_model()


def solve_plot_and_check(inventory, permeation_flux, filename="my_result.png"):
    """Run the simulation with the two given exports, save a plot, check them."""
    if inventory is None or permeation_flux is None:
        raise SystemExit("Not yet! Replace every 'None' in the YOUR TURN block and run again.")

    (t_inv, inv), (t_flux, flux) = _run(_model, [inventory, permeation_flux])

    ref_model, ref_volume, _, ref_back, ref_H = _build_model()
    ref_model.show_progress_bar = False
    (ref_t, ref_inv), (_, ref_flux) = _run(
        ref_model,
        [F.TotalVolume(field=ref_H, volume=ref_volume), F.SurfaceFlux(field=ref_H, surface=ref_back)],
    )

    _plot(t_inv, inv, t_flux, flux, ref_t, ref_inv, ref_flux, filename)

    ok_inv = len(inv) == len(ref_inv) and np.allclose(inv, ref_inv, rtol=0.01)
    ok_flux = len(flux) == len(ref_flux) and np.allclose(
        flux, ref_flux, rtol=0.01, atol=1e-3 * abs(ref_flux).max()
    )
    if ok_inv and ok_flux:
        print("Well done! You measured what is in the wall and what comes out of it.")
        return
    print("Almost there:")
    if not ok_inv:
        print(
            "  - the first one should be the total amount of hydrogen in the whole wall "
            f"(you used {type(inventory).__name__})"
        )
    if not ok_flux:
        if isinstance(permeation_flux, F.SurfaceFlux):
            print("  - the flux is measured on the wrong surface: the detector is at the back")
        else:
            print(
                "  - the second one should be the flux of hydrogen through the back surface "
                f"(you used {type(permeation_flux).__name__})"
            )


def _plot(t_inv, inv, t_flux, flux, ref_t, ref_inv, ref_flux, filename):
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    axs[0].plot(t_inv, inv, linewidth=2, label="your result")
    axs[0].plot(ref_t, ref_inv, "k--", alpha=0.7, label="expected")
    axs[0].set_ylabel("Hydrogen in the wall (H/m$^2$)")
    axs[0].legend()

    axs[1].plot(t_flux, flux, linewidth=2, color="tab:red", label="your result")
    axs[1].plot(ref_t, ref_flux, "k--", alpha=0.7, label="expected")
    axs[1].set_ylabel("Flux out of the back (H/m$^2$/s)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_xlim(0, FINAL_TIME)
    axs[1].legend()

    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
