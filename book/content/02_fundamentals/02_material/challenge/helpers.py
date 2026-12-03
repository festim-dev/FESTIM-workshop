"""Model set-up, plotting and answer-checking for the Materials challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 2e-3  # m
INTERFACE = 0.5e-3  # m
TEMPERATURE = 600  # K

# (D_0 in m2/s, E_D in eV)
TUNGSTEN = (4.1e-7, 0.39)
COPPER = (6.6e-7, 0.39)


def finish_solve_plot_and_check(model, filename="my_result.png"):
    """Add what later chapters cover, run a steady-state diffusion, plot and check."""
    volumes = [s for s in model.subdomains if not isinstance(s, F.SurfaceSubdomain)]
    if any(v is None for v in volumes):
        raise SystemExit("Not yet! Replace every 'None' in the YOUR TURN block and run again.")
    if len(volumes) != 2:
        raise SystemExit("Almost there: my_model.subdomains should hold two volume subdomains.")
    for layer in volumes:
        if not isinstance(layer, F.VolumeSubdomain1D):
            raise SystemExit(
                "Almost there: this is a 1D problem, so each layer must be an "
                f"F.VolumeSubdomain1D (you gave a {type(layer).__name__})."
            )
    tungsten_layer, copper_layer = volumes
    expected_borders = {"tungsten": (0, INTERFACE), "copper": (INTERFACE, THICKNESS)}
    for name, layer in (("tungsten", tungsten_layer), ("copper", copper_layer)):
        borders = sorted(layer.borders)
        if not np.allclose(borders, expected_borders[name]):
            raise SystemExit(
                f"Almost there: the {name} layer should go from {expected_borders[name][0]} "
                f"to {expected_borders[name][1]} m (yours goes from {borders[0]} to {borders[1]})."
            )
    if tungsten_layer.id == copper_layer.id:
        raise SystemExit("Almost there: the two volume subdomains need different ids.")

    x, c = _solve(model)
    c_interface = np.interp(INTERFACE, x, c)
    c_expected = _expected_interface_concentration()
    _plot(x, c, c_expected, filename)

    if np.isclose(c_interface, c_expected, rtol=0.01):
        print("Well done! The profile bends at the interface exactly where it should.")
    else:
        print("Almost there:")
        print(
            f"  - the concentration at the interface is {c_interface:.2f}, "
            f"it should be {c_expected:.2f}"
        )
        print("  - check D_0 and E_D of each material, and where each layer starts and ends")
        print("  - tungsten is on the left (0 to 0.5 mm) and positions are in metres")


def _solve(model):
    surfaces = [s for s in model.subdomains if isinstance(s, F.SurfaceSubdomain1D)]
    left, right = sorted(surfaces, key=lambda s: s.x)

    H = F.Species("H")
    model.species = [H]
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=1, species=H),
        F.FixedConcentrationBC(right, value=0, species=H),
    ]
    model.temperature = TEMPERATURE
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    model.initialise()
    model.run()

    solution = H.post_processing_solution
    x = solution.function_space.mesh.geometry.x[:, 0]
    order = np.argsort(x)
    return x[order], solution.x.array[order]


def _diffusivity(D_0, E_D):
    return D_0 * np.exp(-E_D / (F.k_B * TEMPERATURE))


def _expected_interface_concentration():
    """The same flux crosses both layers, which fixes the concentration between them."""
    conductance_w = _diffusivity(*TUNGSTEN) / INTERFACE
    conductance_cu = _diffusivity(*COPPER) / (THICKNESS - INTERFACE)
    return conductance_w / (conductance_w + conductance_cu)


def _plot(x, c, c_expected, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvspan(0, INTERFACE * 1e3, color="tab:grey", alpha=0.25, label="tungsten")
    ax.axvspan(INTERFACE * 1e3, THICKNESS * 1e3, color="tab:orange", alpha=0.2, label="copper")
    ax.plot(x * 1e3, c, linewidth=2, label="FESTIM with your materials")
    ax.plot(
        np.array([0, INTERFACE, THICKNESS]) * 1e3,
        [1, c_expected, 0],
        "k--",
        alpha=0.7,
        label="expected",
    )
    ax.set_xlabel("Position (mm)")
    ax.set_ylabel("Hydrogen concentration")
    ax.set_xlim(0, THICKNESS * 1e3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
