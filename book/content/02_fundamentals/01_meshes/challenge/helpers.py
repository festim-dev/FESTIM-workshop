"""Plotting and answer-checking for the Meshes challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

R_INNER = 1e-3  # m
R_OUTER = 5e-3  # m
FINE_REGION = 1e-5  # m, measured from the inner surface
MIN_FINE_VERTICES = 100
MAX_VERTICES = 500



def finish_solve_plot_and_check(model, filename="my_result.png"):
    """Finish the model around its mesh, solve it, save a picture, and check the mesh."""
    mesh = model.mesh
    if mesh is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(mesh, F.Mesh1D):
        raise SystemExit("Almost there: my_mesh must be an F.Mesh1D.")

    r = np.sort(np.asarray(mesh.vertices))
    r_solution, c_solution = _finish_and_solve(model, r)
    _plot(r, r_solution, c_solution, filename)
    _check(mesh, r)


def _finish_and_solve(model, r):
    """Add the parts of the script covered in later chapters, then run it.

    Steady-state diffusion through the wall: c = 1 inside, c = 0 outside.
    """
    material = F.Material(D_0=1, E_D=0)
    wall = F.VolumeSubdomain1D(id=1, borders=[r[0], r[-1]], material=material)
    inner = F.SurfaceSubdomain1D(id=1, x=r[0])
    outer = F.SurfaceSubdomain1D(id=2, x=r[-1])
    model.subdomains = [wall, inner, outer]

    H = F.Species("H")
    model.species = [H]
    model.boundary_conditions = [
        F.FixedConcentrationBC(inner, value=1, species=H),
        F.FixedConcentrationBC(outer, value=0, species=H),
    ]
    model.temperature = 500
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    model.initialise()
    model.run()

    solution = H.post_processing_solution
    r_solution = solution.function_space.mesh.geometry.x[:, 0]
    order = np.argsort(r_solution)
    return r_solution[order], solution.x.array[order]


def _plot(r, r_solution, c_solution, filename):
    fig, axs = plt.subplots(3, 1, figsize=(9, 8))

    axs[0].set_title(f"Mesh with {len(r)} vertices")
    axs[0].plot(r, np.zeros_like(r), marker="|", markersize=12, linestyle="none")
    axs[0].set_yticks([])
    axs[0].set_xlabel("Radius (m)")

    axs[1].plot(r[:-1] - r[0], np.diff(r), marker=".")
    axs[1].axvline(FINE_REGION, color="tab:red", linestyle="--", label="end of the fine region")
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Distance from the inner surface (m)")
    axs[1].set_ylabel("Cell size (m)")
    axs[1].legend()

    r_exact = np.linspace(R_INNER, R_OUTER, 200)
    axs[2].plot(r_solution, c_solution, label="FESTIM on your mesh")
    axs[2].plot(
        r_exact,
        np.log(r_exact / R_OUTER) / np.log(R_INNER / R_OUTER),
        "k--",
        alpha=0.6,
        label="what a pipe wall should give",
    )
    axs[2].set_xlabel("Radius (m)")
    axs[2].set_ylabel("Concentration")
    axs[2].legend()

    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


def _check(mesh, r):
    n_fine = int(np.sum(r <= R_INNER + FINE_REGION))
    problems = []
    if not np.isclose(r[0], R_INNER):
        problems.append(f"the mesh should start at r = {R_INNER} (yours starts at {r[0]:.2e})")
    if not np.isclose(r[-1], R_OUTER):
        problems.append(f"the mesh should end at r = {R_OUTER} (yours ends at {r[-1]:.2e})")
    if n_fine < MIN_FINE_VERTICES:
        problems.append(
            f"only {n_fine} vertices in the first 10 microns, {MIN_FINE_VERTICES} are needed"
        )
    if len(r) > MAX_VERTICES:
        problems.append(f"{len(r)} vertices in total, the limit is {MAX_VERTICES}")
    coordinate_system = str(mesh.coordinate_system)
    if coordinate_system != "cylindrical":
        problems.append(
            f"a pipe is round, but your mesh is {coordinate_system} - "
            "see how the blue curve misses the dashed one in the plot"
        )

    if problems:
        print("Almost there:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print(f"Well done! {n_fine} vertices in the first 10 microns, {len(r)} in total.")
