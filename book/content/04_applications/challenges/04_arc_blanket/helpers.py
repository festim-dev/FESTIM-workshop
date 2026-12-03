"""Running, plotting and answer-checking for the ARC blanket challenge.

You do not need to read or change this file to do the challenge.
"""

import os
import sys
from pathlib import Path

import dolfinx
import festim as F
import matplotlib
import numpy as np
import ufl
from dolfinx import fem

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.tri import LinearTriInterpolator, Triangulation

HERE = Path(__file__).parent
# the challenge script reads arc_blanket.bp from its own folder, wherever it is run from
os.chdir(HERE)

if not hasattr(F, "InterfaceReaction"):
    raise SystemExit(
        f"This challenge needs FESTIM 2.2 or newer, and this environment has {F.__version__}.\n"
        "Update the environment (conda env update -f environment.yml) and run again."
    )

DAY = 24 * 3600  # s
FINAL_TIME = 30 * DAY
ATOMS_PER_GRAM = 6.022e23 / 3.016  # tritium atoms in one gram of tritium

# tags of the mesh
VESSEL_TAG, FLIBE_TAG, SHIELD_TAG, WALL_TAG = 1, 2, 3, 4
OUTER_SURFACE, INLET, OUTLET = 12, 13, 14
FLIBE_VESSEL, FLIBE_SHIELD, FLIBE_WALL, SHIELD_WALL = 21, 22, 23, 24
REGION_NAMES = {
    FLIBE_TAG: "FLiBe",
    VESSEL_TAG: "vacuum vessel",
    SHIELD_TAG: "shield",
    WALL_TAG: "tank wall",
}

# the numbers of the brief in challenge.py
INCONEL = {"D_0": 8.49e-7, "E_D": 0.52}
K, K_BACK, K_METAL = 2.2e-4, 2.2e-7, 1e-3  # m/s
STEPSIZE = {
    "initial_value": 10,
    "growth_factor": 1.2,
    "cutback_factor": 0.9,
    "target_nb_iterations": 4,
    "max_stepsize": DAY,
}

# What solution.py gives after 30 days, for the whole reactor. The CI runs solution.py
# against these numbers, so they cannot drift without being noticed.
EXPECTED = {
    "outlet flux": 1.559e20,  # T/s, tritium leaving with the FLiBe
    "permeation flux": 2.96e18,  # T/s, tritium leaking through the tank wall
    "FLiBe": 5.86e22,  # T, tritium held in each region
    "vacuum vessel": 6.63e24,
    "shield": 3.63e23,
    "tank wall": 7.92e23,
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
# Checking what was written, before running
# ------------------------------------------------------------------------------
def _same(a, b):
    try:
        return bool(np.isclose(float(a), float(b), rtol=1e-6))
    except (TypeError, ValueError):
        return False


def _is_field(value):
    """True if this FESTIM value was made from a field read from the file."""
    return isinstance(getattr(value, "input_value", value), fem.Function)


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
    if set(volumes) != set(REGION_NAMES):
        problems.append(
            f"the ids of the four volume subdomains must be the tags of the mesh: "
            f"{VESSEL_TAG} for the vacuum vessel, {FLIBE_TAG} for the blanket, {SHIELD_TAG} for "
            f"the shield and {WALL_TAG} for the tank wall (yours are {sorted(volumes)})"
        )
    wanted = {OUTER_SURFACE, INLET, OUTLET}
    if set(surfaces) != wanted:
        problems.append(
            f"the ids of the three surface subdomains must be the tags of the mesh: "
            f"{OUTER_SURFACE} for the outer surface, {INLET} for the inlet and {OUTLET} for the "
            f"outlet (yours are {sorted(surfaces)})"
        )
    stop_if_problems()
    blanket, vessel, shield, wall = (
        volumes[t] for t in (FLIBE_TAG, VESSEL_TAG, SHIELD_TAG, WALL_TAG)
    )
    outer, inlet, outlet = (surfaces[t] for t in (OUTER_SURFACE, INLET, OUTLET))

    # ---- materials
    if not isinstance(blanket.material.D, fem.Function):
        problems.append(
            "FLiBe: its diffusivity is the field read from the file, so the material of "
            "the blanket needs D=flibe_diffusivity (and no D_0 or E_D)"
        )
    for name, volume in [("vacuum vessel", vessel), ("shield", shield), ("tank wall", wall)]:
        for key, value in INCONEL.items():
            if not _same(getattr(volume.material, key, None), value):
                problems.append(
                    f"the {name} is made of Inconel: {key} should be {value:g} "
                    f"(yours is {getattr(volume.material, key, None)})"
                )

    # ---- species
    tritium = model.species[0]
    if set(tritium.subdomains or []) != {blanket, vessel, shield, wall}:
        problems.append("the tritium lives in the four volumes: subdomains=[..., ..., ..., ...]")

    # ---- interfaces
    reactions = {
        i.id: i for i in (model.interfaces or []) if isinstance(i, F.InterfaceReaction)
    }
    for tag, (first, second), rates in [
        (FLIBE_VESSEL, (blanket, vessel), (K, K_BACK)),
        (FLIBE_SHIELD, (blanket, shield), (K, K_BACK)),
        (FLIBE_WALL, (blanket, wall), (K, K_BACK)),
        (SHIELD_WALL, (shield, wall), (K_METAL, K_METAL)),
    ]:
        names = f"the {REGION_NAMES[first.id]} and the {REGION_NAMES[second.id]}"
        reaction = reactions.get(tag)
        if reaction is None:
            problems.append(
                f"an F.InterfaceReaction is needed between {names} (the tag of that "
                f"interface is {tag})"
            )
            continue
        if list(reaction.subdomains) != [first, second]:
            problems.append(
                f"interface {tag}: it needs subdomains=[the volume of the "
                f"{REGION_NAMES[first.id]}, the volume of the {REGION_NAMES[second.id]}], "
                "in this order"
            )
        if not _same(reaction.k_plus, rates[0]) or not _same(reaction.k_minus, rates[1]):
            problems.append(
                f"interface {tag}: it needs k_plus={rates[0]:g} and k_minus={rates[1]:g} "
                f"(yours are {reaction.k_plus:g} and {reaction.k_minus:g})"
            )

    # ---- source and advection
    sources = [s for s in (model.sources or []) if isinstance(s, F.ParticleSource)]
    if len(sources) != 1 or sources[0].volume is not blanket:
        problems.append("one F.ParticleSource is needed, in the blanket (volume=...)")
    elif not _is_field(sources[0].value):
        problems.append(
            "the value of the F.ParticleSource must be the field read from the file, the "
            "variable called tritium_source"
        )
    drifts = [d for d in (model.drift_terms or []) if isinstance(d, F.AdvectionTerm)]
    if len(drifts) != 1 or drifts[0].subdomain is not blanket:
        problems.append(
            "one F.AdvectionTerm is needed, in the blanket (subdomain=...): only the FLiBe "
            "flows"
        )
    elif not _is_field(drifts[0].velocity):
        problems.append(
            "the velocity of the F.AdvectionTerm must be the field read from the file, "
            "the variable called velocity"
        )

    # ---- boundary conditions
    bcs = model.boundary_conditions or []
    fixed = {bc.subdomain: bc for bc in bcs if isinstance(bc, F.FixedConcentrationBC)}
    outflow = {bc.subdomain for bc in bcs if isinstance(bc, F.OutflowBC)}
    if inlet not in fixed or not _same(fixed[inlet].value, 0.0):
        problems.append(
            "an F.FixedConcentrationBC must set the concentration to 0 on the inlet: the "
            "FLiBe comes in clean"
        )
    if outer not in fixed or not _same(fixed[outer].value, 0.0):
        problems.append(
            "an F.FixedConcentrationBC must set the concentration to 0 on the outer surface"
        )
    if outflow != {outlet}:
        problems.append(
            "an F.OutflowBC is needed on the outlet (and only there), or the tritium "
            "cannot leave with the FLiBe"
        )

    # ---- exports
    fluxes = {e.surface: e for e in (model.exports or []) if isinstance(e, F.SurfaceFlux)}
    totals = {e.volume: e for e in (model.exports or []) if isinstance(e, F.TotalVolume)}
    for surface, name in [(outlet, "outlet"), (outer, "outer surface")]:
        if surface not in fluxes:
            problems.append(f"an F.SurfaceFlux export is needed on the {name}")
    for volume in (blanket, vessel, shield, wall):
        if volume not in totals:
            problems.append(
                f"an F.TotalVolume export is needed in the {REGION_NAMES[volume.id]}"
            )

    # ---- settings
    settings = model.settings
    if not isinstance(settings, F.Settings):
        problems.append("my_settings must be an F.Settings")
        stop_if_problems()
    if not _same(settings.atol, 1e8) or not _same(settings.rtol, 1e-10):
        problems.append(
            f"the settings need atol=1e8 and rtol=1e-10 (yours are {settings.atol:g} and "
            f"{settings.rtol:g})"
        )
    if not settings.transient or not _same(settings.final_time, FINAL_TIME):
        problems.append(
            "the settings need final_time=final_time (30 days): the build-up over time "
            "is wanted, not only the steady state"
        )
    elif not isinstance(settings.stepsize, F.Stepsize):
        problems.append("the settings need stepsize=my_stepsize, an F.Stepsize")
    else:
        stepsize = settings.stepsize
        for key, value in STEPSIZE.items():
            if not _same(getattr(stepsize, key, None), value):
                problems.append(
                    f"stepsize: {key} should be {value:g} (yours is {getattr(stepsize, key, None)})"
                )
        if not any(_same(m, FINAL_TIME) for m in (stepsize.milestones or [])):
            problems.append(
                "stepsize: it needs milestones=[final_time], so that the last step ends "
                "exactly at 30 days"
            )

    stop_if_problems()
    return {
        "tritium": tritium,
        "volumes": {tag: volumes[tag] for tag in REGION_NAMES},
        "outlet flux": fluxes[outlet],
        "permeation flux": fluxes[outer],
        "FLiBe": totals[blanket],
        "vacuum vessel": totals[vessel],
        "shield": totals[shield],
        "tank wall": totals[wall],
        "source": sources[0].value.input_value,
        "velocity": drifts[0].velocity.input_value,
    }


# ------------------------------------------------------------------------------
# Running the model
# ------------------------------------------------------------------------------
def _generation(model, source):
    """Tritium made in the whole blanket (T/s): the source summed around the torus."""
    mesh = model.mesh.mesh
    r = ufl.SpatialCoordinate(mesh)[0]
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=model.volume_meshtags)
    return fem.assemble_scalar(fem.form(2 * np.pi * r * source * dx(FLIBE_TAG)))


def _grams(atoms):
    return atoms / ATOMS_PER_GRAM


def run_plot_and_check(model, prefix="my"):
    """Run the model, print the tritium balance, save three figures and check the numbers."""
    if _still_to_do():
        raise SystemExit(_not_yet_message())
    parts = _find_parts(model)

    model.show_progress_bar = False
    print("Solving 30 days of tritium transport, this takes less than a minute...")
    try:
        model.initialise()
        model.run()
    except Exception as error:
        raise SystemExit(
            "Almost there: FESTIM could not solve this model "
            f"({type(error).__name__}: {str(error).splitlines()[0]}).\n"
            "  - check the tolerances of the settings (atol=1e8, rtol=1e-10)\n"
            "  - check each FESTIM object against the comment above it"
        )

    names = list(EXPECTED)
    time = np.array(parts["outlet flux"].t)
    steps = np.diff(np.concatenate([[0], time]))
    # FESTIM counts a flux as positive when it leaves the model
    history = {name: np.array(parts[name].data) for name in names}
    results = {name: history[name][-1] for name in names}
    generation = _generation(model, parts["source"])

    made = generation * time[-1]
    left = np.sum(history["outlet flux"] * steps)
    leaked = np.sum(history["permeation flux"] * steps)
    held = sum(results[name] for name in REGION_NAMES.values())

    days = time[-1] / DAY
    print(f"After {days:.0f} days, for the whole reactor:")
    print(f"  tritium made by the neutrons        {generation:.3e} T/s  ({_grams(generation) * 1e3:.2f} mg/s)")
    for name, label in [
        ("outlet flux", "leaves through the outlet"),
        ("permeation flux", "leaks through the tank wall"),
    ]:
        print(
            f"  {label:<36}{results[name]:.3e} T/s  ({_grams(results[name]) * 1e3:.3f} mg/s, "
            f"{100 * results[name] / generation:.1f} % of what is made)"
        )
    for name in REGION_NAMES.values():
        label = f"held in the {name}"
        print(f"  {label:<36}{results[name]:.3e} T    ({_grams(results[name]):.2f} g)")
    print(
        f"  balance over the {days:.0f} days: {_grams(made):.0f} g made = {_grams(left):.0f} g "
        f"out with the FLiBe + {_grams(leaked):.1f} g leaked + {_grams(held):.1f} g held "
        f"({100 * (left + leaked + held) / made:.1f} %)"
    )

    _plot_given_fields(model, parts, f"{prefix}_given_fields.png")
    _plot_tritium_map(model, parts, f"{prefix}_tritium_map.png")
    _plot_summary(time, history, generation, f"{prefix}_summary.png")
    _check(results, generation)


# ------------------------------------------------------------------------------
# Checking
# ------------------------------------------------------------------------------
def _check(results, generation):
    if all(abs(results[n] - EXPECTED[n]) < TOLERANCE * EXPECTED[n] for n in EXPECTED):
        share = 100 * results["permeation flux"] / generation
        print(
            f"Well done! After a month {100 * results['outlet flux'] / generation:.0f} % of the "
            f"tritium leaves with the FLiBe, {share:.0f} % leaks through the tank wall, and the "
            f"vacuum vessel holds {_grams(results['vacuum vessel']):.0f} g."
        )
        return

    print("Almost there, the numbers are not the expected ones:")
    print("                          yours       expected")
    for name in EXPECTED:
        print(f"    {name:<17}   {results[name]:.3e}   {EXPECTED[name]:.3e}")
    print("  - check the tolerances of the settings (atol=1e8, rtol=1e-10)")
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

# one colour per region, the same in every figure
REGION_COLOURS = {"FLiBe": HYDROGEN_BLUE, "vacuum vessel": PLUM, "shield": BLUE, "tank wall": RUST}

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

R_LIMITS, Z_LIMITS = (2.2, 7.5), (-5.0, 5.0)  # m


def _add_colourbar(fig, plot, ax, label, ticks=None, **kwargs):
    bar = fig.colorbar(plot, ax=ax, ticks=ticks, pad=0.02, shrink=0.6, aspect=18, **kwargs)
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(which="both", color=TEAL, labelcolor=MUTED, length=3)
    return bar


def _save(fig, filename):
    fig.savefig(HERE / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")


def _outlines(model):
    """The limits of the regions: every tagged edge of the mesh, as line segments."""
    mesh = model.mesh.mesh
    mesh.topology.create_connectivity(1, 2)
    points = dolfinx.mesh.entities_to_geometry(mesh, 1, model.facet_meshtags.indices)
    return mesh.geometry.x[points][:, :, :2]


def _draw_section(ax, segments, label, with_z=False, linewidth=0.5):
    """Axes for the half cross-section that is modelled, with the limits of the regions."""
    ax.add_collection(LineCollection(segments, colors=TEAL, linewidths=linewidth))
    ax.set_aspect("equal")
    ax.set_xlim(*R_LIMITS)
    ax.set_ylim(*Z_LIMITS)
    ax.set_xticks([3, 5, 7])
    ax.set_xlabel("R (m)")
    ax.set_title(label, fontsize=15, color=TEAL, loc="left")
    if with_z:
        ax.set_yticks([-4, 0, 4])
        ax.set_ylabel("Z (m)")
    else:
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])


def _flibe_triangles(model, field):
    """What matplotlib needs to draw a field of the file in the FLiBe only."""
    V = field.function_space
    x, y = V.tabulate_dof_coordinates()[:, :2].T
    tags = model.volume_meshtags
    cells = tags.indices[tags.values == FLIBE_TAG]
    return Triangulation(x, y, V.dofmap.list[cells])


def _all_triangles(field):
    V = field.function_space
    x, y = V.tabulate_dof_coordinates()[:, :2].T
    return Triangulation(x, y, V.dofmap.list)


def _streamlines(ax, triangles, velocity, colour):
    """Lines that follow the FLiBe, from its velocity."""
    R, Z = np.meshgrid(np.linspace(2.4, 7.3, 160), np.linspace(-4.8, 4.8, 320))
    u = velocity.x.array.reshape(-1, 2)
    u_r = LinearTriInterpolator(triangles, u[:, 0])(R, Z)
    u_z = LinearTriInterpolator(triangles, u[:, 1])(R, Z)
    ax.streamplot(R, Z, u_r, u_z, color=colour, density=1.2, linewidth=0.5, arrowsize=0.6)


def _plot_given_fields(model, parts, filename):
    """The three fields that were given: velocity, temperature, tritium production."""
    velocity, temperature, source = parts["velocity"], model.temperature, parts["source"]
    segments = _outlines(model)
    triangles = _flibe_triangles(model, temperature)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11, 6.4), layout="constrained")

        # speed of the FLiBe, in cm/s, with lines that follow the flow
        speed = np.linalg.norm(velocity.x.array.reshape(-1, 2), axis=1) * 100
        plot = axes[0].tripcolor(
            triangles, speed, cmap=VELOCITY_MAP, vmin=0, vmax=15, shading="gouraud", rasterized=True
        )
        _streamlines(axes[0], triangles, velocity, MUTED)
        _add_colourbar(fig, plot, axes[0], "Speed (cm/s)", [0, 5, 10, 15], extend="max")
        _draw_section(axes[0], segments, "FLiBe velocity", with_z=True)
        arrow = {"arrowstyle": "->", "color": TEAL, "linewidth": 0.8}
        axes[0].annotate("In", (5.35, 4.7), (6.2, 4.7), fontsize=13, va="center", arrowprops=arrow)
        leaving = {**arrow, "arrowstyle": "<-"}
        axes[0].annotate("Out", (5.35, -4.7), (6.2, -4.7), fontsize=13, va="center", arrowprops=leaving)

        # temperature, in degrees C, in the FLiBe and in the metal
        plot = axes[1].tripcolor(
            _all_triangles(temperature), temperature.x.array - 273.15,
            cmap=TEMPERATURE_MAP, vmin=500, vmax=700, shading="gouraud", rasterized=True,
        )  # fmt: skip
        _add_colourbar(fig, plot, axes[1], "Temperature (°C)", [500, 600, 700], extend="max")
        _draw_section(axes[1], segments, "Temperature")

        # tritium made by the neutrons, in the FLiBe
        top = 10 ** np.ceil(np.log10(source.x.array.max()))
        plot = axes[2].tripcolor(
            triangles, np.maximum(source.x.array, top * 1e-4),
            cmap=CONCENTRATION_MAP, norm=LogNorm(top * 1e-4, top), shading="gouraud",
            rasterized=True,
        )  # fmt: skip
        _add_colourbar(fig, plot, axes[2], "Tritium made (T/m³/s)", extend="min")
        _draw_section(axes[2], segments, "Tritium production")
        _save(fig, filename)


def _plot_tritium_map(model, parts, filename):
    """The tritium concentration after 30 days: in the FLiBe, and in the metal."""
    tritium = parts["tritium"]
    segments = _outlines(model)
    solutions = {
        tag: tritium.subdomain_to_post_processing_solution[volume]
        for tag, volume in parts["volumes"].items()
    }
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 7.4), layout="constrained")

        flibe = solutions[FLIBE_TAG]
        values = np.clip(flibe.x.array, 0, None)
        scale = 10 ** np.floor(np.log10(max(np.percentile(values, 98), 1.0)))
        top = float(np.ceil(np.percentile(values, 98) / scale))
        plot = axes[0].tripcolor(
            _all_triangles(flibe), values / scale, cmap=CONCENTRATION_MAP, vmin=0, vmax=top,
            shading="gouraud", rasterized=True,
        )  # fmt: skip
        _streamlines(axes[0], _flibe_triangles(model, parts["velocity"]), parts["velocity"], GREY)
        _add_colourbar(
            fig, plot, axes[0],
            f"Tritium concentration (10$^{{{int(np.log10(scale))}}}$ T/m³)", [0, top], extend="max",
        )  # fmt: skip
        _draw_section(axes[0], segments, "In the FLiBe", with_z=True)

        metals = [t for t in solutions if t != FLIBE_TAG]
        highest = max(solutions[t].x.array.max() for t in metals)
        top = 10 ** np.ceil(np.log10(max(highest, 1.0)))
        for tag in metals:
            plot = axes[1].tripcolor(
                _all_triangles(solutions[tag]),
                np.clip(solutions[tag].x.array, top * 1e-4, None),
                cmap=CONCENTRATION_MAP, norm=LogNorm(top * 1e-4, top), shading="gouraud",
                rasterized=True,
            )  # fmt: skip
        _add_colourbar(fig, plot, axes[1], "Tritium concentration (T/m³)", extend="min")
        # thin outlines, or they would hide the tank wall (2 cm thick)
        _draw_section(axes[1], segments, "In the Inconel", linewidth=0.15)
        notes = [
            ("Vacuum\nvessel", (3.42, 0.4), (3.8, 0.9)),
            ("Shield", (2.8, -1.3), (3.8, -1.0)),
            ("Tank wall", (5.66, -3.0), (5.95, -3.0)),
        ]
        for text, tip, position in notes:
            axes[1].annotate(
                text, tip, position, fontsize=13, va="center",
                arrowprops={"arrowstyle": "-", "color": TEAL, "linewidth": 0.8},
            )  # fmt: skip
        _save(fig, filename)


def _plot_summary(time, history, generation, filename):
    """The engineering answers over the 30 days: what each region holds, what leaves."""
    days = time / DAY
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(11, 4.6), layout="constrained", width_ratios=[1, 1.25]
        )

        # tritium held in each region, in grams, labelled at the end of each line
        # (the tank wall and the shield end close together: their labels are moved apart)
        shifts = {"tank wall": 7, "shield": -7}
        for name, colour in REGION_COLOURS.items():
            grams = _grams(history[name])
            left.plot(days, grams, color=colour)
            left.annotate(
                f"{name[0].upper()}{name[1:]}  {grams[-1]:.2g} g", (days[-1], grams[-1]),
                xytext=(8, shifts.get(name, 0)), textcoords="offset points", color=colour,
                va="center", fontsize=13,
            )  # fmt: skip
        left.set_yscale("log")
        left.set_ylim(1e-3, 1e2)
        left.set_yticks([1e-3, 0.1, 10], ["0.001", "0.1", "10"])
        left.set_ylabel("Tritium held (g)")

        # tritium leaving, in mg/s. What the neutrons make is the reference.
        made = _grams(generation) * 1e3
        right.axhline(made, color=GREY, linewidth=1.5, linestyle=(0, (4, 3)))
        right.annotate(
            f"Made by the neutrons  {made:.2f} mg/s", (1.5 / (24 * 60), made), xytext=(0, 5),
            textcoords="offset points", color=MUTED, va="bottom", fontsize=13,
        )  # fmt: skip
        for name, label, colour, shift, align in [
            ("outlet flux", "Leaves through\nthe outlet", HYDROGEN_BLUE, -62, "top"),
            ("permeation flux", "Leaks through\nthe tank wall", RUST, 8, "bottom"),
        ]:
            flux = _grams(history[name]) * 1e3
            right.plot(days, flux, color=colour)
            right.annotate(
                f"{label}  {flux[-1]:.2g} mg/s", (days[-1], flux[-1]), xytext=(0, shift),
                textcoords="offset points", color=colour, va=align, ha="right", fontsize=13,
            )  # fmt: skip
        right.set_ylim(0, 1.0)
        right.set_yticks([0, 0.5, 1.0])
        right.set_ylabel("Tritium flux (mg/s)")

        # the FLiBe fills up in minutes and the metal in weeks: a time axis that shows both
        for ax in (left, right):
            ax.set_xscale("log")
            ax.set_xlim(1 / (24 * 60), days[-1])
            ax.set_xticks([1 / (24 * 60), 1 / 24, 1, 30], ["1 min", "1 hour", "1 day", "30 d"])
            ax.minorticks_off()
            ax.set_xlabel("Time since the start")
        _save(fig, filename)
