"""Running, plotting and answer-checking for the permeator challenge.

You do not need to read or change this file to do the challenge.
"""

import os
import sys
from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

if not hasattr(F, "InterfaceReaction"):
    raise SystemExit(
        f"This challenge needs FESTIM 2.2 or newer, and this environment has {F.__version__}.\n"
        "Update the environment (conda env update -f environment.yml) and run again."
    )

HERE = Path(__file__).parent
# the challenge script reads its data files from its own folder, wherever it is run from
os.chdir(HERE)

RADIUS = 0.003  # m, inner radius of the tube
MEAN_VELOCITY = 4.0  # m/s, mean velocity of the salt in the tube
TEST_STAND_LENGTH = 24.0  # m
INLET_CONCENTRATION = 1e13  # T/m3, tritium in the salt that enters the tube
BECQUEREL_PER_ATOM = np.log(2) / (12.32 * 365.25 * 24 * 3600)  # activity of one T atom

# tags of the mesh
SALT, WALL, INLET, OUTLET, INTERFACE = 1, 2, 3, 4, 5
BUBBLERS = (6, 7, 8, 9)

K_BACK = 2.2e-7  # m/s, rate back from the vanadium to the salt (given in the script)

# The value of k that was used to make the fake measurements (see _make_fake_measurements)
TRUE_K = 2.2e-4  # m/s

# What solution.py finds. The CI runs solution.py against these numbers, so they cannot
# drift without being noticed.
BEST_K = 2.2e-4  # m/s, the k that fits the measurements best (to two digits)
BEST_MISFIT = 0.8  # the misfit with that k
GOOD_MISFIT = 1.6  # a fit is called good below this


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
# The measurements
# ------------------------------------------------------------------------------
def _load_measurements():
    """Times (hours), tritium collected by each bubbler (Bq, one row per section) and
    its uncertainty (Bq), from bubbler_measurements.csv."""
    data = np.genfromtxt(HERE / "bubbler_measurements.csv", delimiter=",", names=True)
    sections = [f"section_{i + 1}_Bq" for i in range(len(BUBBLERS))]
    measured = np.array([data[name] for name in sections])
    uncertainty = np.array([data[name.replace("Bq", "uncertainty_Bq")] for name in sections])
    return data["time_h"], measured, uncertainty


def _collected(rates, hours):
    """Tritium in each bubbler (Bq) after these hours, from what reaches it (T/s)."""
    seconds = np.asarray(hours) * 3600
    return np.asarray(rates)[:, None] * seconds[None, :] * BECQUEREL_PER_ATOM


# ------------------------------------------------------------------------------
# Running the model
# ------------------------------------------------------------------------------
def _hints(model):
    """Things that are wrong in the way the model is built."""
    hints = []
    if str(getattr(model.mesh, "coordinate_system", "")).lower().find("cylindrical") < 0:
        hints.append(
            "the mesh is not cylindrical, so FESTIM sees a flat channel instead of a tube"
        )

    volumes = {s.id: s for s in model.subdomains if isinstance(s, F.VolumeSubdomain)}
    if set(volumes) != {SALT, WALL}:
        hints.append(
            f"the ids of the two volume subdomains must be the tags of the mesh, {SALT} "
            f"for the salt and {WALL} for the vanadium (yours are {sorted(volumes)})"
        )
    surfaces = sorted(s.id for s in model.subdomains if isinstance(s, F.SurfaceSubdomain))
    if surfaces != sorted((INLET, OUTLET, *BUBBLERS)):
        hints.append(
            f"the inlet has the tag {INLET} and the outlet the tag {OUTLET} in the mesh "
            f"(your surface subdomains have the ids {surfaces})"
        )

    interfaces = list(model.interfaces or [])
    reactions = [i for i in interfaces if isinstance(i, F.InterfaceReaction)]
    if not reactions:
        hints.append("the interface between the salt and the vanadium must be an F.InterfaceReaction")
    else:
        reaction = reactions[0]
        if reaction.id != INTERFACE:
            hints.append(f"the interface has the tag {INTERFACE} in the mesh")
        if [s.id for s in reaction.subdomains] != [SALT, WALL]:
            hints.append(
                "the tritium goes from the salt to the vanadium, so the interface needs "
                "subdomains=[salt, wall], in this order"
            )
        if not np.isclose(reaction.k_minus, K_BACK):
            hints.append(
                f"the rate back from the vanadium to the salt is k_back: k_minus=k_back "
                f"({K_BACK:g} m/s)"
            )

    drifts = [t for t in (model.drift_terms or []) if isinstance(t, F.AdvectionTerm)]
    if not drifts:
        hints.append("there is no advection: the salt does not carry the tritium along the tube")
    elif drifts[0].subdomain.id != SALT:
        hints.append("the advection term acts in the salt, not in the vanadium")

    bcs = model.boundary_conditions or []
    recombining = {bc.subdomain.id for bc in bcs if isinstance(bc, F.SurfaceReactionBC)}
    if not set(BUBBLERS) <= recombining:
        hints.append(
            "the four F.SurfaceReactionBC of the bubbler surfaces (given in the script) "
            "must be in the boundary conditions"
        )
    fixed = [bc for bc in bcs if isinstance(bc, F.FixedConcentrationBC)]
    outflow = [bc for bc in bcs if isinstance(bc, F.OutflowBC)]
    if not any(bc.subdomain.id == INLET for bc in fixed):
        hints.append("there is no F.FixedConcentrationBC on the inlet")
    if not outflow:
        hints.append("there is no F.OutflowBC on the outlet")
    elif outflow[0].subdomain.id != OUTLET:
        hints.append("the F.OutflowBC is not on the outlet")

    if model.settings.transient:
        hints.append("the model must be steady state: transient=False in F.Settings")
    return hints


def _run(model):
    """Run the model. Returns what reaches each bubbler (T/s), the positions along the
    tube (m) and the tritium concentration of the salt there (T/m3)."""
    if _still_to_do():
        raise SystemExit(_not_yet_message())
    hints = _hints(model)
    if hints:
        raise SystemExit("Almost there:\n" + "\n".join(f"  - {hint}" for hint in hints))

    exports = [e for e in (model.exports or []) if isinstance(e, F.SurfaceFlux)]
    to_bubblers = {e.surface.id: e for e in exports if e.surface.id in BUBBLERS}
    if set(to_bubblers) != set(BUBBLERS):
        raise SystemExit(
            "Almost there: the exports must be the four F.SurfaceFlux of the bubblers."
        )

    model.show_progress_bar = False
    model.initialise()
    model.run()
    rates = np.array([abs(to_bubblers[tag].data[-1]) for tag in BUBBLERS])

    tritium = model.species[0]
    salt = next(s for s in model.subdomains if isinstance(s, F.VolumeSubdomain) and s.id == SALT)
    solution = tritium.subdomain_to_post_processing_solution[salt]
    r, z = solution.function_space.tabulate_dof_coordinates()[:, :2].T
    c = solution.x.array
    stations = np.unique(np.round(z, 9))
    mean = np.empty_like(stations)
    for i, station in enumerate(stations):
        here = np.isclose(z, station)
        order = np.argsort(r[here])
        # average over the cross-section of the tube
        mean[i] = np.trapezoid(c[here][order] * r[here][order], r[here][order]) / (RADIUS**2 / 2)
    return rates, stations, mean


def _misfit(rates, hours, measured, uncertainty):
    """How far the model is from the measurements: about 1 when it goes through the
    error bars, much more when it does not."""
    simulated = _collected(rates, hours)
    return np.mean(((simulated - measured) / uncertainty) ** 2)


def run_plot_and_check(model, prefix="my"):
    """Run the model, then compare it with what the four bubblers collected."""
    rates, z, concentration = _run(model)
    k = model.interfaces[0].k_plus
    _test_stand(k, rates, z, concentration, prefix)


def _test_stand(k, rates, z, concentration, prefix):
    hours, measured, uncertainty = _load_measurements()
    misfit = _misfit(rates, hours, measured, uncertainty)
    simulated = _collected(rates, hours)

    print(f"Test stand, with k = {k:.3g} m/s")
    print("  tritium collected after 8 hours (Bq):")
    print("                   bubbler 1   bubbler 2   bubbler 3   bubbler 4")
    print("    measured    " + "".join(f"{v:12.0f}" for v in measured[:, -1]))
    print("    your model  " + "".join(f"{v:12.0f}" for v in simulated[:, -1]))
    print(f"  misfit: {misfit:.1f}   (the smaller the better; below {GOOD_MISFIT} is a good fit)")
    _plot_fit(k, rates, hours, measured, uncertainty, f"{prefix}_permeator_fit.png")

    if not np.isclose(concentration[0], INLET_CONCENTRATION, rtol=1e-2):
        print(
            f"Almost there: the salt enters with {concentration[0]:.3g} T/m3, it should be "
            f"{INLET_CONCENTRATION:.0e} (inlet_concentration)."
        )
    elif misfit < GOOD_MISFIT:
        print(
            f"Well done! With k = {k:.3g} m/s your model goes through the measurements of "
            "all four bubblers.\nKeep this value of k: the next challenge uses it in a "
            "heat exchanger."
        )
    else:
        too_much = np.mean(simulated[:, -1] / measured[:, -1]) > 1
        print(
            "Almost there: your model collects "
            + ("more" if too_much else "less")
            + " tritium than the bubblers did. Make k "
            + ("smaller" if too_much else "larger")
            + " and run again."
        )


# ------------------------------------------------------------------------------
# Plotting, in the FESTIM workshop style
# ------------------------------------------------------------------------------
TEAL, MUTED, HAIR, AMBER = "#1a4848", "#56706f", "#c9d4d2", "#f7b000"
HYDROGEN_BLUE, GREY = "#3d78d8", "#9fb0ae"
SERIES = ["#3d78d8", "#3b7ea1", "#7a5c8e", "#c8553d"]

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


def _plot_fit(k, rates, hours, measured, uncertainty, filename):
    """What the four bubblers collected (points) and what the model predicts (lines)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        time = np.linspace(0, hours[-1], 50)
        model = _collected(rates, time)
        for i, colour in enumerate(SERIES):
            ax.plot(time, model[i], color=colour)
            ax.errorbar(
                hours, measured[i], yerr=uncertainty[i], fmt="o", color=colour, capsize=3,
                linewidth=1.2, markersize=5, clip_on=False, zorder=3,
            )  # fmt: skip
        # the sections are labelled at the end of their measurements, spread out so that
        # the labels do not sit on top of each other
        top = max(measured.max(), model.max())
        heights = measured[:, -1].copy()
        for i in range(len(heights) - 2, -1, -1):
            heights[i] = max(heights[i], heights[i + 1] + 0.075 * top)
        for i, colour in enumerate(SERIES):
            ax.annotate(
                f"Section {i + 1}", (hours[-1], heights[i]), xytext=(14, 0),
                textcoords="offset points", color=colour, va="center", fontsize=14,
            )  # fmt: skip
        mantissa, exponent = f"{k:.2e}".split("e")
        ax.annotate(
            f"lines: FESTIM model\nk = {mantissa} × 10$^{{{int(exponent)}}}$ m/s\npoints: bubblers",
            (0.04, 0.98), xycoords="axes fraction", va="top", color=MUTED, fontsize=14,
        )  # fmt: skip
        ax.set_xlim(0, hours[-1])
        ax.set_ylim(0, 1.05 * top)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.locator_params(axis="y", nbins=4)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Tritium collected (Bq)")
        fig.savefig(HERE / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


# ------------------------------------------------------------------------------
# How the fake measurements were made (run once, the result is bubbler_measurements.csv)
# ------------------------------------------------------------------------------
def _make_fake_measurements(model, seed=5, noise=0.04):
    """Run the solution's model built with TRUE_K, add some noise, write the csv file."""
    rates, _, _ = _run(model)
    hours = np.arange(1.0, 9.0)
    exact = _collected(rates, hours)
    # each count is uncertain by a few percent, and never by less than 20 Bq
    uncertainty = np.maximum(noise * exact, 20.0)
    noisy = exact + np.random.default_rng(seed).normal(0, 1, exact.shape) * uncertainty
    names = [f"section_{i + 1}_Bq" for i in range(len(BUBBLERS))]
    names += [f"section_{i + 1}_uncertainty_Bq" for i in range(len(BUBBLERS))]
    with open(HERE / "bubbler_measurements.csv", "w") as f:
        f.write("time_h," + ",".join(names) + "\n")
        for j, hour in enumerate(hours):
            values = [f"{v:.1f}" for v in noisy[:, j]] + [f"{v:.1f}" for v in uncertainty[:, j]]
            f.write(f"{hour:.0f}," + ",".join(values) + "\n")
