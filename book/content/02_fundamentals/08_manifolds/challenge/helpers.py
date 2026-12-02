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


def _run(crack=None, show_progress_bar=True):
    """Hydrogen crosses a square block of metal from left to right, with or without a crack."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 60, 60)
    bulk = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=D_BULK, E_D=0.0),
        locator=lambda x: np.full_like(x[0], True, dtype=bool),
    )
    left = F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[0], 0.0))
    right = F.SurfaceSubdomain(id=4, locator=lambda x: np.isclose(x[0], 1.0))
    H_bulk = F.Species("H_bulk", subdomains=[bulk])

    subdomains = [bulk, left, right]
    species = [H_bulk]
    sources = []
    boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=1.0, species=H_bulk),
        F.FixedConcentrationBC(subdomain=right, value=0.0, species=H_bulk),
    ]
    flux_out = F.SurfaceFlux(field=H_bulk, surface=right)

    if crack is not None:
        H_crack = F.Species("H_crack", subdomains=[crack])
        crack_mouth = F.SurfaceSubdomain(id=5, dim=0, locator=lambda x: np.isclose(x[0], 0.0))
        mapping = {"c_bulk": H_bulk, "c_crack": H_crack}
        subdomains += [crack, crack_mouth]
        species.append(H_crack)
        sources.append(
            F.ParticleSource(
                volume=crack,
                species=H_crack,
                value=lambda c_bulk, c_crack: K_EXCHANGE * (c_bulk - c_crack),
                species_dependent_value=mapping,
            )
        )
        boundary_conditions += [
            F.ParticleFluxBC(
                subdomain=crack,
                species=H_bulk,
                value=lambda c_bulk, c_crack: -K_EXCHANGE * (c_bulk - c_crack),
                species_dependent_value=mapping,
            ),
            F.FixedConcentrationBC(subdomain=crack_mouth, value=1.0, species=H_crack),
        ]

    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh(mesh),
        subdomains=subdomains,
        species=species,
        sources=sources,
        boundary_conditions=boundary_conditions,
        exports=[flux_out],
        temperature=500,
        settings=F.Settings(atol=1e-12, rtol=1e-10, transient=False),
    )
    model.show_progress_bar = show_progress_bar
    model.initialise()
    model.run()
    return H_bulk.subdomain_to_post_processing_solution[bulk], abs(flux_out.data[-1])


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


def solve_plot_and_check(crack, filename="my_result.png"):
    """Run the simulation with and without the crack, save a plot, check the answer."""
    if crack is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    problem = _early_problems(crack)
    if problem:
        raise SystemExit(f"Almost there: {problem}.")

    c_plain, flux_plain = _run(show_progress_bar=False)
    c_crack, flux_crack = _run(crack)
    _, flux_ref = _run(_reference_crack(), show_progress_bar=False)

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
