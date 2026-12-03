"""Model set-up, plotting and answer-checking for the Manifolds challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import dolfinx
import festim as F
import matplotlib
import numpy as np
from mpi4py import MPI

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

CRACK_HEIGHT = 0.3  # m
D_BULK = 1e-3  # m2/s
D_CRACK = 5e-2  # m2/s
K_EXCHANGE = 1e-1  # m/s, how easily hydrogen hops between the crack and the metal



def _build(crack=None):
    """The model as the challenge script leaves it (without a crack if none is given)."""
    model = F.HydrogenTransportProblemDiscontinuous()
    model.show_progress_bar = False
    model.mesh = F.Mesh(dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 60, 60))
    block = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=D_BULK, E_D=0.0),
        locator=lambda x: np.full_like(x[0], True, dtype=bool),
    )
    left = F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[0], 0.0))
    right = F.SurfaceSubdomain(id=4, locator=lambda x: np.isclose(x[0], 1.0))
    H_metal = F.Species("H_metal", subdomains=[block])
    if crack is None:
        model.subdomains = [block, left, right]
        model.species = [H_metal]
    else:
        model.subdomains = [block, crack, left, right]
        model.species = [H_metal, F.Species("H_crack", subdomains=[crack])]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=1.0, species=H_metal),
        F.FixedConcentrationBC(subdomain=right, value=0.0, species=H_metal),
    ]
    return model


def _finish_and_run(model):
    """Add the parts of the script that the challenge leaves out, then run it.

    These are the exchange of hydrogen between the crack and the metal, the mouth of the
    crack (where hydrogen enters it), the temperature and the settings.
    """
    block = next(s for s in model.subdomains if isinstance(s, F.VolumeSubdomain) and s.id == 1)
    right = next(s for s in model.subdomains if isinstance(s, F.SurfaceSubdomain) and s.id == 4)
    H_metal = model.species[0]

    if len(model.species) > 1:
        H_crack = model.species[1]
        crack = H_crack.subdomains[0]
        crack_mouth = F.SurfaceSubdomain(id=5, dim=0, locator=lambda x: np.isclose(x[0], 0.0))
        mapping = {"c_bulk": H_metal, "c_crack": H_crack}
        model.subdomains = list(model.subdomains) + [crack_mouth]
        model.sources = [
            F.ParticleSource(
                volume=crack,
                species=H_crack,
                value=lambda c_bulk, c_crack: K_EXCHANGE * (c_bulk - c_crack),
                species_dependent_value=mapping,
            )
        ]
        model.boundary_conditions = list(model.boundary_conditions) + [
            F.ParticleFluxBC(
                subdomain=crack,
                species=H_metal,
                value=lambda c_bulk, c_crack: -K_EXCHANGE * (c_bulk - c_crack),
                species_dependent_value=mapping,
            ),
            F.FixedConcentrationBC(subdomain=crack_mouth, value=1.0, species=H_crack),
        ]

    flux_out = F.SurfaceFlux(field=H_metal, surface=right)
    model.exports = [flux_out]
    model.temperature = 500
    model.settings = F.Settings(atol=1e-12, rtol=1e-10, transient=False)
    model.initialise()
    model.run()
    return H_metal.subdomain_to_post_processing_solution[block], abs(flux_out.data[-1])


def _reference_crack():
    return F.VolumeSubdomain(
        id=2,
        material=F.Material(D_0=D_CRACK, E_D=0.0),
        dim=1,
        locator=lambda x: np.isclose(x[1], CRACK_HEIGHT),
    )


def _early_problems(crack):
    """Things that can be checked before running, so that the message stays friendly."""
    if not isinstance(crack, F.VolumeSubdomain):
        return "the crack must be an F.VolumeSubdomain"
    if getattr(crack, "dim", None) != 1:
        return (
            "FESTIM does not know that the crack is a line: a subdomain that is one "
            "dimension less than the mesh has to say so"
        )
    points = np.array([[0.1, 0.9, 0.5, 0.3], [CRACK_HEIGHT, CRACK_HEIGHT, 0.5, 0.9], [0, 0, 0, 0]])
    try:
        found = np.asarray(crack.locator(points), dtype=bool)
    except Exception:
        return "the locator of the crack could not be used: it should be a function of x"
    if not np.array_equal(found, [True, True, False, False]):
        return (
            f"the crack is not in the right place: it runs from left to right at a "
            f"height of y = {CRACK_HEIGHT} m (remember that x[0] is x and x[1] is y)"
        )
    return None


def finish_solve_plot_and_check(model, filename="my_result.png"):
    """Finish the model, run it with and without the crack, save a plot, check the answer."""
    crack = model.species[1].subdomains[0]
    if crack is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    problem = _early_problems(crack)
    if problem:
        raise SystemExit(f"Almost there: {problem}.")

    c_plain, flux_plain = _finish_and_run(_build())
    c_crack, flux_crack = _finish_and_run(model)
    _, flux_ref = _finish_and_run(_build(_reference_crack()))

    _plot(c_plain, c_crack, flux_plain, flux_crack, filename)

    if np.isclose(flux_crack, flux_ref, rtol=0.01):
        print(
            f"Well done! The crack lets {flux_crack / flux_plain:.1f} times more "
            "hydrogen through the block."
        )
    else:
        print("Almost there:")
        print(
            f"  - with your crack {flux_crack / flux_plain:.2f} times more hydrogen gets "
            f"through, it should be {flux_ref / flux_plain:.2f} times"
        )
        print(f"  - check the material of the crack: D_0 = {D_CRACK} m2/s and E_D = 0")


def _plot(c_plain, c_crack, flux_plain, flux_crack, filename):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    titles = [
        f"No crack\nhydrogen getting through: {flux_plain:.2e}",
        f"With your crack\nhydrogen getting through: {flux_crack:.2e}",
    ]
    for ax, u, title in zip(axs, [c_plain, c_crack], titles):
        coords = u.function_space.tabulate_dof_coordinates()
        contours = ax.tricontourf(
            coords[:, 0], coords[:, 1], u.x.array, levels=np.linspace(0, 1, 41)
        )
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[1].axhline(CRACK_HEIGHT, color="white", linestyle="--", linewidth=1, label="where the crack should be")
    axs[1].legend(loc="upper right")
    fig.colorbar(contours, ax=axs, label="Hydrogen concentration")
    fig.savefig(Path(__file__).parent / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
