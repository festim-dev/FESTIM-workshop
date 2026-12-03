"""Running, plotting and answer-checking for the heat exchanger challenge.

You do not need to read or change this file to do the challenge.
"""

import os
import sys
from pathlib import Path

import festim as F
import matplotlib
import numpy as np
from dolfinx import fem
from scipy.interpolate import RegularGridInterpolator

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation

HERE = Path(__file__).parent
# the challenge script reads heat_exchanger.bp from its own folder, wherever it is run from
os.chdir(HERE)

if not hasattr(F, "InterfaceReaction"):
    raise SystemExit(
        f"This challenge needs FESTIM 2.2 or newer, and this environment has {F.__version__}.\n"
        "Update the environment (conda env update -f environment.yml) and run again."
    )

LENGTH = 0.2  # m
# heights (m) of: bottom of the primary channel, interface, secondary side of the wall,
# top of the secondary channel
Y_BOTTOM, Y_INTERFACE, Y_SECONDARY, Y_TOP = 0.0, 0.004, 0.005, 0.009

# tags of the mesh
FLIBE_TAG, VANADIUM_TAG, NITRATE_TAG = 1, 2, 3
PRIMARY_INLET, PRIMARY_OUTLET, SECONDARY_INLET, SECONDARY_OUTLET = 4, 5, 6, 7
FLIBE_VANADIUM, VANADIUM_NITRATE = 8, 9

INLET_CONCENTRATION = 1e20  # T/m3

# the numbers of the table in challenge.py
MATERIALS = {
    "FLiBe": {"D_0": 9.3e-7, "E_D": 0.435},
    "vanadium": {"D_0": 3.1e-8, "E_D": 0.045},
    "nitrate salt": {"D_0": 2e-7, "E_D": 0.3},
}

# the rate constant measured on the test stand of challenge 2, and the values that a
# fit by hand can reasonably give
K_TEST_STAND = 2.2e-4  # m/s
K_RANGE = (1.9e-4, 2.5e-4)
K_BACK = 2.2e-7  # m/s, back from the vanadium to the FLiBe (given in the script)
K_NITRATE = 1e-6  # m/s, from the vanadium to the nitrate salt (given in the script)

# What solution.py gives, per metre of depth. The CI runs solution.py against these
# numbers, so they cannot drift without being noticed.
EXPECTED = {
    "in": 7.916e14,  # T/s, tritium coming in with the FLiBe
    "primary out": 7.117e14,  # T/s, tritium leaving with the FLiBe
    "secondary out": 8.00e13,  # T/s, tritium leaving with the nitrate salt
    "inventory": 8.24e16,  # T, tritium held in the vanadium
}
TOLERANCE = 0.03  # relative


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
# The fluid dynamics results over the whole exchanger, for the first figure
# ------------------------------------------------------------------------------
def _overview():
    """Temperature and velocity in the two channels and the wall, as computed beforehand."""
    return dict(np.load(HERE / "heat_exchanger_overview.npz"))


def _temperature_at(points):
    """The temperature (K) at these (x, y) points, from the fluid dynamics results."""
    data = _overview()
    table = RegularGridInterpolator(
        (data["x"], data["y"]), data["T"], bounds_error=False, fill_value=None
    )
    return table(points)


# ------------------------------------------------------------------------------
# Checking what was written, before running
# ------------------------------------------------------------------------------
def _same(a, b):
    try:
        return bool(np.isclose(float(a), float(b), rtol=1e-6))
    except (TypeError, ValueError):
        return False


def _find_parts(model):
    """The pieces of the model that the plots and the checks need.

    Everything that does not match the brief is listed in one "Almost there" message.
    """
    problems = []

    def stop_if_problems():
        if problems:
            raise SystemExit("Almost there:\n" + "\n".join(f"  - {p}" for p in problems))

    # ---- subdomains
    volumes = {s.id: s for s in model.subdomains if isinstance(s, F.VolumeSubdomain)}
    surfaces = {s.id: s for s in model.subdomains if isinstance(s, F.SurfaceSubdomain)}
    if set(volumes) != {FLIBE_TAG, VANADIUM_TAG, NITRATE_TAG}:
        problems.append(
            f"the ids of the three volume subdomains must be the tags of the mesh: "
            f"{FLIBE_TAG} for the FLiBe, {VANADIUM_TAG} for the vanadium and {NITRATE_TAG} for the "
            f"nitrate salt (yours are {sorted(volumes)})"
        )
    wanted = {PRIMARY_INLET, PRIMARY_OUTLET, SECONDARY_INLET, SECONDARY_OUTLET}
    if set(surfaces) != wanted:
        problems.append(
            f"the ids of the four surface subdomains must be the tags of the mesh, "
            f"{sorted(wanted)} (yours are {sorted(surfaces)})"
        )
    stop_if_problems()
    flibe, vanadium, nitrate = (volumes[t] for t in (FLIBE_TAG, VANADIUM_TAG, NITRATE_TAG))
    primary_in, primary_out, secondary_in, secondary_out = (
        surfaces[t] for t in (PRIMARY_INLET, PRIMARY_OUTLET, SECONDARY_INLET, SECONDARY_OUTLET)
    )

    # ---- materials
    for name, volume in [("FLiBe", flibe), ("vanadium", vanadium), ("nitrate salt", nitrate)]:
        for key, value in MATERIALS[name].items():
            if not _same(getattr(volume.material, key, None), value):
                problems.append(
                    f"{name}: {key} should be {value:g} "
                    f"(yours is {getattr(volume.material, key, None)})"
                )

    # ---- species
    tritium = model.species[0]
    if set(tritium.subdomains or []) != {flibe, vanadium, nitrate}:
        problems.append("the tritium lives in the three volumes: subdomains=[..., ..., ...]")

    # ---- interfaces
    reactions = {
        i.id: i for i in (model.interfaces or []) if isinstance(i, F.InterfaceReaction)
    }
    first = reactions.get(FLIBE_VANADIUM)
    if first is None:
        problems.append(
            f"an F.InterfaceReaction is needed between the FLiBe and the vanadium (the tag "
            f"of that interface is {FLIBE_VANADIUM})"
        )
    else:
        if list(first.subdomains) != [flibe, vanadium]:
            problems.append(
                f"interface {FLIBE_VANADIUM}: the tritium goes from the FLiBe to the "
                "vanadium, so it needs subdomains=[the FLiBe volume, the vanadium volume], "
                "in this order"
            )
        if not _same(first.k_minus, K_BACK):
            problems.append(
                f"interface {FLIBE_VANADIUM}: k_minus should be k_back, {K_BACK:g} m/s "
                f"(yours is {first.k_minus:g})"
            )
        if not K_RANGE[0] <= first.k_plus <= K_RANGE[1]:
            problems.append(
                f"interface {FLIBE_VANADIUM}: k_plus should be the k measured on the test "
                f"stand of challenge 2, about {K_TEST_STAND:g} m/s (yours is {first.k_plus:g})"
            )
    second = reactions.get(VANADIUM_NITRATE)
    if second is None:
        problems.append(
            f"an F.InterfaceReaction is needed between the vanadium and the nitrate salt "
            f"(the tag of that interface is {VANADIUM_NITRATE})"
        )
    else:
        if list(second.subdomains) != [vanadium, nitrate]:
            problems.append(
                f"interface {VANADIUM_NITRATE}: the tritium goes from the vanadium to the "
                "nitrate salt, so it needs subdomains=[the vanadium volume, the nitrate "
                "volume], in this order"
            )
        if not _same(second.k_plus, K_NITRATE) or second.k_minus != 0:
            problems.append(
                f"interface {VANADIUM_NITRATE}: it needs k_plus=k_nitrate ({K_NITRATE:g} "
                "m/s) and k_minus=0"
            )

    # ---- temperature
    if not isinstance(model.temperature, fem.Function):
        problems.append(
            "the temperature of the model must be the field read from the file, the "
            "variable called temperature (not a number)"
        )

    # ---- advection
    drifts = [d for d in (model.drift_terms or []) if isinstance(d, F.AdvectionTerm)]
    moving = {d.subdomain for d in drifts}
    if moving != {flibe, nitrate}:
        problems.append(
            "two F.AdvectionTerm are needed, one in the FLiBe and one in the nitrate "
            "salt: both salts flow, the vanadium does not"
        )
    elif any(not isinstance(d.velocity.input_value, fem.Function) for d in drifts):
        problems.append(
            "the velocity of the advection terms must be the field read from the file, "
            "the variable called velocity"
        )

    # ---- boundary conditions
    bcs = model.boundary_conditions or []
    fixed = {bc.subdomain: bc for bc in bcs if isinstance(bc, F.FixedConcentrationBC)}
    outflow = {bc.subdomain for bc in bcs if isinstance(bc, F.OutflowBC)}
    if primary_in not in fixed or not _same(fixed[primary_in].value, INLET_CONCENTRATION):
        problems.append(
            "an F.FixedConcentrationBC must set the concentration to inlet_concentration "
            "on the inlet of the FLiBe"
        )
    if secondary_in not in fixed or not _same(fixed[secondary_in].value, 0.0):
        problems.append(
            "an F.FixedConcentrationBC must set the concentration to 0 on the inlet of "
            "the nitrate salt: it comes in clean"
        )
    if outflow != {primary_out, secondary_out}:
        problems.append(
            "an F.OutflowBC is needed on each of the two outlets (and only there), or "
            "the tritium cannot leave with the salts"
        )

    # ---- exports
    fluxes = {e.surface: e for e in (model.exports or []) if isinstance(e, F.SurfaceFlux)}
    for surface, name in [
        (primary_in, "inlet of the FLiBe"),
        (primary_out, "outlet of the FLiBe"),
        (secondary_out, "outlet of the nitrate salt"),
    ]:
        if surface not in fluxes:
            problems.append(f"an F.SurfaceFlux export is needed on the {name}")
    totals = {e.volume: e for e in (model.exports or []) if isinstance(e, F.TotalVolume)}
    if vanadium not in totals:
        problems.append("an F.TotalVolume export is needed in the vanadium volume")

    # ---- settings
    if model.settings.transient:
        problems.append("the settings need transient=False: only the steady state is wanted")

    stop_if_problems()
    return {
        "flibe": flibe,
        "vanadium": vanadium,
        "nitrate": nitrate,
        "tritium": tritium,
        "in": fluxes[primary_in],
        "primary out": fluxes[primary_out],
        "secondary out": fluxes[secondary_out],
        "inventory": totals[vanadium],
    }


# ------------------------------------------------------------------------------
# Running the model
# ------------------------------------------------------------------------------
def run_plot_and_check(model, prefix="my"):
    """Run the model, print the tritium balance, save three figures and check the numbers."""
    if _still_to_do():
        raise SystemExit(_not_yet_message())
    parts = _find_parts(model)

    model.show_progress_bar = False
    print("Solving the tritium transport, this takes a few seconds...")
    try:
        model.initialise()
        model.run()
    except Exception as error:
        raise SystemExit(
            "Almost there: FESTIM could not solve this model "
            f"({type(error).__name__}: {str(error).splitlines()[0]}).\n"
            "  - check the tolerances of the settings (atol=1e10, rtol=1e-10)\n"
            "  - check each FESTIM object against the comment above it"
        )

    # FESTIM counts a flux as positive when it leaves the model
    results = {name: abs(parts[name].data[-1]) for name in EXPECTED}
    lost = 100 * results["secondary out"] / results["in"]

    print("Tritium balance of the heat exchanger, per metre of depth:")
    print(f"  comes in with the FLiBe              {results['in']:.3e} T/s")
    print(f"  leaves with the FLiBe                {results['primary out']:.3e} T/s")
    print(f"  leaves with the nitrate salt         {results['secondary out']:.3e} T/s")
    print(f"  so {lost:.1f} % of the tritium ends up in the secondary loop")
    print(f"  held in the vanadium wall            {results['inventory']:.3e} T")

    _plot_flow_fields(f"{prefix}_flow_fields.png")
    _plot_tritium_map(parts, f"{prefix}_tritium_map.png")
    _plot_summary(results, f"{prefix}_summary.png")
    _check(results)


# ------------------------------------------------------------------------------
# Checking
# ------------------------------------------------------------------------------
def _check(results):
    if all(abs(results[n] - EXPECTED[n]) < TOLERANCE * EXPECTED[n] for n in EXPECTED):
        lost = 100 * results["secondary out"] / results["in"]
        print(
            f"Well done! With the k measured on the test stand, {lost:.0f} % of the tritium "
            "leaves the exchanger with the nitrate salt."
        )
        return

    print("Almost there, the numbers are not the expected ones:")
    print("                        yours       expected")
    for name in EXPECTED:
        print(f"    {name:<15}   {results[name]:.3e}   {EXPECTED[name]:.3e}")
    balance = results["in"] - results["primary out"] - results["secondary out"]
    if abs(balance) > 0.03 * results["in"]:
        print(
            "  - what comes in is not what goes out: check the settings (atol=1e10, "
            "rtol=1e-10, transient=False)"
        )
    print("  - check each FESTIM object against the comment above it")
    sys.exit(1)


# ------------------------------------------------------------------------------
# Plotting, in the FESTIM workshop style
# ------------------------------------------------------------------------------
TEAL, MUTED, HAIR, AMBER = "#1a4848", "#56706f", "#c9d4d2", "#f7b000"
HYDROGEN_BLUE, BLUE, PLUM, RUST, GREY = "#3d78d8", "#3b7ea1", "#7a5c8e", "#c8553d", "#9fb0ae"

# white (no tritium) to hydrogen blue to teal (the highest concentration)
CONCENTRATION_MAP = LinearSegmentedColormap.from_list(
    "tritium", ["#ffffff", HYDROGEN_BLUE, TEAL]
)
TEMPERATURE_MAP = LinearSegmentedColormap.from_list(
    "temperature", ["#fbf1e6", "#eaa57f", RUST, "#7d2f20"]
)
VELOCITY_MAP = LinearSegmentedColormap.from_list("velocity", ["#ffffff", "#b9a6c6", PLUM])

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

MM, CM = 1000, 100  # the plots show heights in mm and lengths in cm


def _add_colourbar(fig, plot, ax, label, ticks):
    bar = fig.colorbar(plot, ax=ax, ticks=ticks, pad=0.02, aspect=12)
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(color=TEAL, labelcolor=MUTED, length=3)
    return bar


def _cell_edges(centres, first, last):
    """Edges of the cells whose centres are given."""
    middles = (centres[1:] + centres[:-1]) / 2
    return np.concatenate([[first], middles, [last]])


def _draw_exchanger(ax, top=Y_TOP):
    """Outline of the exchanger and of its wall, with the heights in mm."""
    for y in (Y_INTERFACE, Y_SECONDARY):
        if y <= top:
            ax.axhline(y * MM, color=TEAL, linewidth=0.8)
    ax.set_xlim(0, LENGTH * CM)
    ax.set_ylim(0, top * MM)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylabel("Height (mm)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)


def _save(fig, filename):
    fig.savefig(HERE / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


def _plot_flow_fields(filename):
    """The two given fields: temperature in the whole exchanger, velocity of the salt."""
    _openfoam = _overview()
    x, y = _openfoam["x"], _openfoam["y"]
    x_edges = _cell_edges(x, 0, LENGTH) * CM
    with plt.rc_context(STYLE):
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(11, 5.6), sharex=True, layout="constrained"
        )

        # temperature, in degrees C
        plot = top.pcolormesh(
            x_edges,
            _cell_edges(y, 0, Y_TOP) * MM,
            _openfoam["T"].T - 273.15,
            cmap=TEMPERATURE_MAP,
            vmin=500,
            vmax=700,
            rasterized=True,
        )
        _add_colourbar(fig, plot, top, "Temperature (°C)", [500, 600, 700])

        # speed of the salt, in mm/s (the vanadium does not move: it stays white)
        for rows, table in [
            (_openfoam["y_primary"], _openfoam["u_primary"]),
            (_openfoam["y_secondary"], _openfoam["u_secondary"]),
        ]:
            speed = np.abs(table[:, 1:-1, 0])
            plot = bottom.pcolormesh(
                x_edges,
                _cell_edges(rows[1:-1], rows[0], rows[-1]) * MM,
                speed.T * 1000,
                cmap=VELOCITY_MAP,
                vmin=0,
                vmax=3,
                rasterized=True,
            )
        _add_colourbar(fig, plot, bottom, "Speed (mm/s)", [0, 1, 2, 3])

        for ax in (top, bottom):
            _draw_exchanger(ax)
            ax.set_yticks([0, 4, 5, 9])
            box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2}
            ax.text(0.4, 2, "FLiBe  →", va="center", fontsize=13, bbox=box)
            ax.text(19.6, 7, "←  Nitrate salt", va="center", ha="right", fontsize=13, bbox=box)
        bottom.set_xlabel("Distance from the FLiBe inlet (cm)")
        _save(fig, filename)


def _triangles(function):
    """What matplotlib needs to draw a FESTIM result: the points and the triangles."""
    V = function.function_space
    x, y = V.tabulate_dof_coordinates()[:, :2].T
    return Triangulation(x * CM, y * MM, V.dofmap.list)


def _plot_tritium_map(parts, filename):
    """The tritium concentration in the nitrate salt (top), the vanadium and the FLiBe."""
    tritium = parts["tritium"]
    panels = [
        ("nitrate", "Tritium in the nitrate salt  ←", (Y_SECONDARY, Y_TOP), [5, 7, 9], 1.6),
        ("vanadium", "Tritium in the vanadium wall", (Y_INTERFACE, Y_SECONDARY), [4, 5], 0.8),
        ("flibe", "Tritium in the FLiBe  →", (0, Y_INTERFACE), [0, 2, 4], 1.6),
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            3, 1, figsize=(11, 6.6), sharex=True, layout="constrained",
            height_ratios=[p[4] for p in panels],
        )  # fmt: skip
        for ax, (name, label, (low, high), ticks, _) in zip(axes, panels):
            solution = tritium.subdomain_to_post_processing_solution[parts[name]]
            values = np.clip(solution.x.array, 0, None) / INLET_CONCENTRATION
            top = 1.0 if name == "flibe" else float(np.ceil(np.percentile(values, 99.5)))
            plot = ax.tripcolor(
                _triangles(solution), values, cmap=CONCENTRATION_MAP, vmin=0, vmax=top,
                shading="gouraud", rasterized=True,
            )  # fmt: skip
            bar = _add_colourbar(fig, plot, ax, "", [0, top])
            bar.ax.set_ylim(0, top)
            ax.set_xlim(0, LENGTH * CM)
            ax.set_ylim(low * MM, high * MM)
            ax.set_yticks(ticks)
            ax.set_ylabel("Height (mm)")
            box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2}
            ax.text(
                0.985, 0.5, label, transform=ax.transAxes, va="center", ha="right",
                fontsize=13, bbox=box,
            )  # fmt: skip
            for side in ("top", "right"):
                ax.spines[side].set_visible(True)
        axes[-1].set_xticks([0, 5, 10, 15, 20])
        axes[-1].set_xlabel("Distance from the FLiBe inlet (cm)")
        fig.text(
            1.03, 0.5, "Tritium concentration (1 = in the FLiBe at the inlet)",
            rotation=90, va="center", ha="left", color=MUTED,
        )  # fmt: skip
        _save(fig, filename)


def _plot_summary(results, filename):
    """Where the tritium that comes in goes, and how much of it the wall holds."""
    with_flibe = 100 * results["primary out"] / results["in"]
    with_nitrate = 100 * results["secondary out"] / results["in"]
    mantissa, exponent = f"{results['inventory']:.1e}".split("e")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 2.6))
        ax.barh(0, with_flibe, height=0.5, color=GREY)
        # the one thing to look at: the tritium that gets into the secondary loop
        ax.barh(0, with_nitrate, left=with_flibe, height=0.5, color=AMBER)
        ax.text(
            with_flibe / 2, 0, f"stays in the FLiBe: {with_flibe:.1f} %", ha="center",
            va="center", color=TEAL, fontsize=15,
        )  # fmt: skip
        ax.annotate(
            f"leaves with the nitrate salt: {with_nitrate:.1f} %",
            (with_flibe + with_nitrate / 2, 0.25), xytext=(0, 26), textcoords="offset points",
            ha="right", color=TEAL, fontsize=15,
            arrowprops={"arrowstyle": "-", "color": TEAL, "linewidth": 0.8},
        )  # fmt: skip
        ax.text(
            0, -0.42,
            f"Held in the vanadium wall meanwhile: {mantissa} × 10$^{{{int(exponent)}}}$ "
            "tritium atoms per metre of depth",
            transform=ax.transAxes, va="top", color=TEAL, fontsize=15,
        )  # fmt: skip
        ax.set_xlim(0, with_flibe + with_nitrate)
        ax.set_ylim(-0.5, 0.9)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Of the tritium that comes in with the FLiBe (%)", loc="left")
        _save(fig, filename)
