"""Model set-up, plotting and answer-checking for the Gas enclosures challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 1e-3  # m
AREA = 1e-2  # m2, area of the wall facing the chamber
VOLUME = 2e-5  # m3
TEMPERATURE = 600.0  # K
PUMPING_SPEED = 1e-8  # m3/s
FINAL_TIME = 5000.0  # s


def _build_model():
    model = F.HydrogenTransportProblemDiscontinuous()
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, num=100))
    material = F.Material(D_0=1e-7, E_D=0.2)
    slab = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=THICKNESS)
    model.subdomains = [slab, left, right]

    hydrogen = F.Species("H", subdomains=[slab])
    model.species = [hydrogen]
    model.temperature = TEMPERATURE

    gas = F.GasSpecies(name="H2", initial_pressure=0.0)
    # at the surface two H atoms leave the wall as one H2 molecule (and the reverse)
    model.boundary_conditions = [
        F.SurfaceReactionBC(
            reactant=[hydrogen, hydrogen],
            gas_pressure=gas,
            k_r0=1e-26,
            E_kr=0.0,
            k_d0=1e14,
            E_kd=0.0,
            subdomain=right,
        )
    ]
    # the wall starts full of hydrogen
    model.initial_conditions = [F.InitialConcentration(value=1e21, species=hydrogen, volume=slab)]
    model.settings = F.Settings(
        atol=1e10, rtol=1e-10, transient=True, final_time=FINAL_TIME, stepsize=F.Stepsize(50)
    )
    return model, right, gas


def _run(model, gas, enclosure):
    model.enclosures = [enclosure]
    pressure = F.GasPressure(field=gas)
    model.exports = [pressure]
    model.initialise()
    model.run()
    return np.array(pressure.t), np.array(pressure.data)


def _reference(with_pump):
    model, right, gas = _build_model()
    model.show_progress_bar = False
    enclosure = F.Enclosure(
        volume=VOLUME,
        species=[gas],
        temperature=TEMPERATURE,
        surfaces={right: AREA},
        openings=[F.Pump(pumping_speed=PUMPING_SPEED)] if with_pump else [],
    )
    return _run(model, gas, enclosure)


# The objects the challenge script needs to write its enclosure
_model, wall_surface, H2 = _build_model()


def solve_plot_and_check(chamber, filename="my_result.png"):
    """Run the simulation with the given enclosure, save a plot, check it."""
    if chamber is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(chamber, F.Enclosure):
        raise SystemExit("Almost there: the chamber must be an F.Enclosure.")

    t, pressure = _run(_model, H2, chamber)
    t_closed, pressure_closed = _reference(with_pump=False)
    t_ref, pressure_ref = _reference(with_pump=True)

    _plot(t, pressure, t_closed, pressure_closed, t_ref, pressure_ref, filename)

    if np.allclose(pressure, pressure_ref, rtol=0.02, atol=1e-3 * pressure_ref.max()):
        print("Well done! The chamber fills up with hydrogen, then the pump empties it.")
        return
    print("Almost there:")
    if pressure.max() < 1e-3 * pressure_ref.max():
        print(
            "  - no gas reaches the chamber: it must be told which surface it touches, "
            f"and the area of that surface ({AREA} m2)"
        )
    elif np.allclose(pressure, pressure_closed, rtol=0.02):
        print("  - the gas never leaves the chamber: the pump is missing")
    else:
        print(
            f"  - check the numbers: volume {VOLUME} m3, temperature {TEMPERATURE:.0f} K, "
            f"area {AREA} m2, pumping speed {PUMPING_SPEED} m3/s"
        )


def _plot(t, pressure, t_closed, pressure_closed, t_ref, pressure_ref, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t_closed, pressure_closed, color="tab:orange", label="same chamber without a pump")
    ax.plot(t, pressure, linewidth=2, label="your result")
    ax.plot(t_ref, pressure_ref, "k--", alpha=0.7, label="expected")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure in the chamber (Pa)")
    ax.set_xlim(0, FINAL_TIME)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
