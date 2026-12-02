"""Running, plotting and answer-checking for the FLiBe tank challenge.

You do not need to read or change this file to do the challenge.
"""

import os
import sys
from pathlib import Path

import festim as F
import gmsh
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation

HERE = Path(__file__).parent
# the challenge script reads tank.msh from its own folder, wherever it is run from
os.chdir(HERE)

WIDTH = 1.0  # m, inner width of the tank
HEIGHT = 1.0  # m, inner height of the tank
WALL = 0.05  # m, thickness of the steel wall
TOTAL_WIDTH = WIDTH + 2 * WALL
TOTAL_HEIGHT = HEIGHT + 2 * WALL



def _quiet_gmsh_initialize(*args, **kwargs):
    """Reading a .msh file prints a dozen lines of gmsh messages. Keep the terminal clean."""
    _gmsh_initialize(*args, **kwargs)
    gmsh.option.setNumber("General.Terminal", 0)


_gmsh_initialize = gmsh.initialize
gmsh.initialize = _quiet_gmsh_initialize

# tags of the mesh (see make_mesh.py)
STEEL_TAG, SALT_TAG, OUTSIDE_TAG, INTERFACE_TAG = 1, 2, 3, 4

DAY = 24 * 3600  # s
HALF_LIFE = 12.32 * 365.25 * DAY  # s
ATOMS_PER_GRAM = 6.022e23 / 3.016
INITIAL_MASS = 1.0  # g

# What solution.py gives after one year, in grams. The CI runs solution.py against
# these numbers, so they cannot drift without being noticed.
EXPECTED = {"salt": 0.191, "steel": 0.068, "permeated": 0.712, "decayed": 0.029}
TOLERANCE = 0.01  # g


# ------------------------------------------------------------------------------
# "Not yet" message while the script is unfinished
# ------------------------------------------------------------------------------
def _still_to_do():
    """Names that are still None in the challenge script, in the order they appear."""
    main = vars(sys.modules["__main__"])
    return [name for name, value in main.items() if value is None and not name.startswith("_")]


def _not_yet_message():
    return (
        "Not yet! These are still None in the YOUR TURN blocks:\n    "
        + ", ".join(_still_to_do())
    )


def _friendly_not_yet(exc_type, exc, traceback):
    """FESTIM stops with a traceback when it is given a None. Say what is missing instead."""
    if _still_to_do():
        print(_not_yet_message())
    else:
        sys.__excepthook__(exc_type, exc, traceback)


sys.excepthook = _friendly_not_yet


# ------------------------------------------------------------------------------
# Running the model
# ------------------------------------------------------------------------------
def _find_parts(model):
    """The pieces of the model that the plots and the checks need."""
    volumes = [s for s in model.subdomains if isinstance(s, F.VolumeSubdomain)]
    if len(volumes) != 2:
        raise SystemExit("Almost there: the model needs two volume subdomains (salt and steel).")
    by_id = {v.id: v for v in volumes}
    if set(by_id) != {STEEL_TAG, SALT_TAG}:
        raise SystemExit(
            f"Almost there: the ids of the two volume subdomains must be the tags of the "
            f"mesh, {STEEL_TAG} for the steel and {SALT_TAG} for the FLiBe "
            f"(yours are {sorted(by_id)})."
        )
    salt, steel = by_id[SALT_TAG], by_id[STEEL_TAG]
    surfaces = [s for s in model.subdomains if isinstance(s, F.SurfaceSubdomain)]
    if [s.id for s in surfaces] != [OUTSIDE_TAG]:
        raise SystemExit(
            f"Almost there: the outer surface of the tank has the tag {OUTSIDE_TAG} in the "
            f"mesh (your surface subdomain has the id {[s.id for s in surfaces]})."
        )
    if [i.id for i in model.interfaces] != [INTERFACE_TAG]:
        raise SystemExit(
            f"Almost there: the interface has the tag {INTERFACE_TAG} in the mesh."
        )

    exports = model.exports or []
    in_salt = [e for e in exports if isinstance(e, F.TotalVolume) and e.volume is salt]
    in_steel = [e for e in exports if isinstance(e, F.TotalVolume) and e.volume is steel]
    flux = [e for e in exports if isinstance(e, F.SurfaceFlux)]
    if not (in_salt and in_steel and flux):
        raise SystemExit(
            "Almost there: the exports must be the total amount of tritium in the salt, "
            "the total amount in the steel, and the flux through the outer surface."
        )
    return salt, steel, in_salt[0], in_steel[0], flux[0]


def _run(model, message, save_fields=True):
    """Run the model one time step after another and work out where the tritium is."""
    if _still_to_do():
        raise SystemExit(_not_yet_message())
    salt, steel, in_salt, in_steel, flux = _find_parts(model)
    tritium = model.species[0]

    model.show_progress_bar = False
    model.initialise()
    c_salt = tritium.subdomain_to_post_processing_solution[salt]
    c_steel = tritium.subdomain_to_post_processing_solution[steel]

    # the concentration is saved after every time step, to plot it later
    print(message)
    saved_salt, saved_steel = [], []
    final_time = model.settings.final_time
    while model.t.value < final_time:
        model.iterate()
        if save_fields:
            saved_salt.append(c_salt.x.array.copy())
            saved_steel.append(c_steel.x.array.copy())

    time = np.array(in_salt.t)
    steps = np.diff(np.concatenate([[0], time]))
    days = time / DAY
    mass = {
        "salt": np.array(in_salt.data) / ATOMS_PER_GRAM,
        "steel": np.array(in_steel.data) / ATOMS_PER_GRAM,
    }
    # tritium lost (g): the loss rates (g/s) are summed over the time steps
    decay_rate = np.log(2) / HALF_LIFE * (mass["salt"] + mass["steel"])
    mass["permeated"] = np.cumsum(np.abs(np.array(flux.data)) / ATOMS_PER_GRAM * steps)
    mass["decayed"] = np.cumsum(decay_rate * steps)
    fields = [(c_salt, saved_salt), (c_steel, saved_steel)]
    return days, mass, fields


def run_plot_and_check(model, prefix="my"):
    """Run the model, save two figures and an animation, and check the tritium balance."""
    days, mass, fields = _run(
        model, "Running one year of tritium transport, this takes about 20 seconds..."
    )

    print(f"After {days[-1]:.0f} days, out of {INITIAL_MASS} g of tritium:")
    print(f"  in the salt         {mass['salt'][-1]:.2f} g")
    print(f"  in the steel wall   {mass['steel'][-1]:.2f} g")
    print(f"  permeated           {mass['permeated'][-1]:.2f} g")
    print(f"  decayed             {mass['decayed'][-1]:.2f} g")

    _plot_balance(days, mass, f"{prefix}_tritium_balance.png")
    _plot_snapshots(days, fields, f"{prefix}_tank_snapshots.png")
    _animate(days, fields, f"{prefix}_tank.gif")
    _check(days, mass)


def run_balance(model, temperature_celsius):
    """Run the model and return the days and where the tritium is (g) on each of them."""
    days, mass, _ = _run(
        model, f"Running one year at {temperature_celsius:.0f} °C...", save_fields=False
    )
    return days, mass


def plot_temperature_sweep(results, prefix="my"):
    """One tritium balance per temperature, side by side.

    results is a dictionary: temperature in °C -> (days, mass), as given by run_balance.
    """
    names = ["salt", "steel", "permeated", "decayed"]
    print()
    print("After one year (g):   " + "".join(f"{LABELS[name]:>20}" for name in names))
    for celsius, (days, mass) in results.items():
        print(f"  {celsius:>5.0f} °C          " + "".join(f"{mass[n][-1]:>20.2f}" for n in names))

    filename = f"{prefix}_balance_vs_temperature.png"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(results), figsize=(11, 4.2), sharey=True, layout="constrained"
        )
        for ax, (celsius, (days, mass)) in zip(axes, results.items()):
            ax.stackplot(
                days,
                *[mass[name] for name in names],
                colors=[COLOURS[name] for name in names],
                edgecolor="white",
                linewidth=0.6,
            )
            ax.set_title(f"{celsius:.0f} °C", fontsize=15, color=TEAL)
            ax.set_xlim(0, days[-1])
            ax.set_ylim(0, INITIAL_MASS)
            ax.set_xticks([0, 365])
            # keep the two numbers inside their own panel
            for label, side in zip(ax.get_xticklabels(), ["left", "right"]):
                label.set_horizontalalignment(side)
            ax.set_yticks([0, 0.5, 1])
        axes[0].set_ylabel("Tritium (g)")
        fig.supxlabel("Time (days)", color=MUTED, fontsize=15)
        # the bands are labelled once, at the right of the last panel
        _, last_mass = list(results.values())[-1]
        heights = [0.08, 0.36, 0.64, 0.92]
        for name, height in zip(names, heights):
            axes[-1].annotate(
                LABELS[name],
                (1, height),
                xycoords="axes fraction",
                xytext=(10, 0),
                textcoords="offset points",
                color=COLOURS[name],
                va="center",
                fontsize=14,
            )
        fig.savefig(HERE / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


# ------------------------------------------------------------------------------
# Checking
# ------------------------------------------------------------------------------
def _check(days, mass):
    final = {name: values[-1] for name, values in mass.items()}
    if all(abs(final[name] - EXPECTED[name]) < TOLERANCE for name in EXPECTED):
        print("Well done! After a year most of the tritium has left through the wall.")
        return

    print("Almost there, the tritium balance is not the expected one:")
    print("                       yours    expected")
    for name in EXPECTED:
        print(f"    {name:<12}      {final[name]:6.2f}      {EXPECTED[name]:6.2f}")
    if not np.isclose(days[-1], 365):
        print(f"  - the simulation lasts {days[-1]:.0f} days, it should last 365")
    if len(days) != 365:
        print(f"  - the simulation took {len(days)} time steps, one per day would be 365")
    total = sum(final.values())
    if abs(total - INITIAL_MASS) > 0.05:
        print(
            f"  - the four numbers add up to {total:.2f} g instead of {INITIAL_MASS} g: check "
            "the initial concentration, and that the decay happens in both materials"
        )
    if final["permeated"] < 0.01:
        print("  - nothing gets out: check the boundary condition on the outer surface")
    if final["steel"] < 1e-3 and final["permeated"] < 0.01:
        print("  - nothing enters the steel: check the interface and the two solubilities")
    print("  - check the numbers of the two materials (D_0, E_D, K_S_0, E_K_S) and their laws")


# ------------------------------------------------------------------------------
# Plotting, in the FESTIM workshop style
# ------------------------------------------------------------------------------
TEAL, MUTED, HAIR = "#1a4848", "#56706f", "#c9d4d2"
HYDROGEN_BLUE, BLUE, RUST, GREY = "#3d78d8", "#3b7ea1", "#c8553d", "#9fb0ae"

# one colour per place the tritium can be, the same in every figure
COLOURS = {"salt": HYDROGEN_BLUE, "steel": BLUE, "permeated": RUST, "decayed": GREY}
LABELS = {
    "salt": "In the salt",
    "steel": "In the steel wall",
    "permeated": "Permeated",
    "decayed": "Decayed",
}
# white (no tritium) to hydrogen blue to teal (the starting concentration and above)
CONCENTRATION_MAP = LinearSegmentedColormap.from_list(
    "tritium", ["#ffffff", HYDROGEN_BLUE, TEAL]
)

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Overpass", "Source Sans 3", "DejaVu Sans"],
    "font.size": 15,
    "text.color": TEAL,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": TEAL,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": TEAL,
    "ytick.color": TEAL,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "lines.linewidth": 2.2,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def _plot_balance(days, mass, filename):
    names = ["salt", "steel", "permeated", "decayed"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.stackplot(
            days,
            *[mass[name] for name in names],
            colors=[COLOURS[name] for name in names],
            edgecolor="white",
            linewidth=0.8,
        )
        # each band is labelled at its right end, in its own colour, with its final value
        bottom = 0.0
        for name in names:
            final = mass[name][-1]
            ax.annotate(
                f"{LABELS[name]}  {final:.2f} g",
                (days[-1], bottom + final / 2),
                xytext=(8, 0),
                textcoords="offset points",
                color=COLOURS[name],
                va="center",
                fontsize=14,
            )
            bottom += final
        ax.set_xlim(0, days[-1])
        ax.set_ylim(0, INITIAL_MASS)
        ax.set_xticks([0, 100, 200, 300, 365])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Tritium (g)")
        fig.savefig(HERE / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


def _plot_tank(ax, days, fields, step):
    """Plot the tritium concentration in the salt and in the steel at one time step."""
    c_max = INITIAL_MASS * ATOMS_PER_GRAM / (WIDTH * HEIGHT)
    for field, saved in fields:
        V = field.function_space
        x, y = V.tabulate_dof_coordinates()[:, :2].T
        plot = ax.tripcolor(
            Triangulation(x, y, V.dofmap.list),
            saved[step] / c_max,
            cmap=CONCENTRATION_MAP,
            vmin=0,
            vmax=1,
            shading="gouraud",
            rasterized=True,
        )
    # outlines of the tank and of the salt
    ax.plot(
        [0, TOTAL_WIDTH, TOTAL_WIDTH, 0, 0],
        [0, 0, TOTAL_HEIGHT, TOTAL_HEIGHT, 0],
        color=TEAL,
        linewidth=1.2,
    )
    ax.plot(
        [WALL, WALL + WIDTH, WALL + WIDTH, WALL, WALL],
        [WALL, WALL, WALL + HEIGHT, WALL + HEIGHT, WALL],
        color=TEAL,
        linewidth=0.8,
    )
    ax.set_title(f"Day {days[step]:.0f}", fontsize=15, color=TEAL)
    ax.set_aspect("equal")
    ax.axis("off")
    return plot


def _add_colourbar(fig, plot, axes):
    bar = fig.colorbar(plot, ax=axes, extend="max", shrink=0.85, ticks=[0, 0.5, 1])
    bar.set_label("Tritium concentration\n(1 = in the salt at the start)", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(color=TEAL, labelcolor=MUTED, length=3)


def _plot_snapshots(days, fields, filename):
    last = len(days) - 1
    steps = [min(step, last) for step in (0, 29, 179, 364)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), layout="constrained")
        for ax, step in zip(axes, steps):
            plot = _plot_tank(ax, days, fields, step)
        _add_colourbar(fig, plot, axes)
        fig.savefig(HERE / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


def _animate(days, fields, filename):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 4.6), layout="constrained")
        plot = _plot_tank(ax, days, fields, 0)
        _add_colourbar(fig, plot, ax)

        def update(step):
            ax.clear()
            _plot_tank(ax, days, fields, step)

        frames = range(0, len(days), max(1, len(days) // 36))
        FuncAnimation(fig, update, frames=frames).save(
            HERE / filename, writer="pillow", fps=8, dpi=70
        )
        plt.close(fig)
    print(f"Animation saved to {filename} - click on it to open it.")
