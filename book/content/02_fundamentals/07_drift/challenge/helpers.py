"""Model set-up, plotting and answer-checking for the Drift terms challenge.

You do not need to read or change this file to do the challenge.
"""

from pathlib import Path

import festim as F
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw plots to a file instead of a window
import matplotlib.pyplot as plt

THICKNESS = 1e-3  # m
T_COLD, T_HOT = 500.0, 1000.0  # K
Q_STAR = 0.2  # eV
VOLTAGE = 0.1  # V


def potential(x):
    """Electric potential in the wall: 0.1 V on the left, falling to 0 V on the right."""
    return VOLTAGE * (1 - x[0] / THICKNESS)


def _build_model():
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh1D(np.linspace(0, THICKNESS, 201))
    material = F.Material(D_0=1e-7, E_D=0.2)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS], material=material)
    model.subdomains = [volume]  # no surfaces: nothing can get in or out

    hydrogen = F.Species("H")
    model.species = [hydrogen]
    model.temperature = lambda x: T_COLD + (T_HOT - T_COLD) * x[0] / THICKNESS
    model.initial_conditions = [F.InitialConcentration(value=1.0, species=hydrogen, volume=volume)]
    model.settings = F.Settings(atol=1e-12, rtol=1e-10, final_time=5000)
    model.settings.stepsize = F.Stepsize(50, growth_factor=1.2, target_nb_iterations=4)
    return model, volume, hydrogen


def _run(model, hydrogen):
    model.initialise()
    model.run()
    solution = hydrogen.post_processing_solution
    x = solution.function_space.mesh.geometry.x[:, 0]
    order = np.argsort(x)
    return x[order], solution.x.array[order]


def _reference(with_electric_field):
    model, volume, hydrogen = _build_model()
    model.show_progress_bar = False
    model.drift_terms = [F.SoretTerm(species=hydrogen, Q_star=Q_STAR, subdomain=volume)]
    if with_electric_field:
        model.drift_terms.append(
            F.ElectromigrationTerm(
                species=hydrogen, charge=1, potential=potential, subdomain=volume
            )
        )
    return _run(model, hydrogen)


# The objects the challenge script needs to write its drift terms
_model, wall, H = _build_model()


def solve_plot_and_check(drift_terms, filename="my_result.png"):
    """Run the simulation with the given drift terms, save a plot, check it."""
    if drift_terms is None:
        raise SystemExit("Not yet! Replace the 'None' in the YOUR TURN block and run again.")
    if not isinstance(drift_terms, (list, tuple)):
        raise SystemExit(
            "Almost there: drift_terms must be a list, like [first_term, second_term]."
        )

    _model.drift_terms = list(drift_terms)
    x, c = _run(_model, H)
    x_soret, c_soret = _reference(with_electric_field=False)
    x_ref, c_ref = _reference(with_electric_field=True)

    _plot(x, c, x_soret, c_soret, x_ref, c_ref, filename)

    if np.allclose(c, c_ref, rtol=0.02):
        print("Well done! The electric field pushes back against the temperature gradient.")
        return
    print("Almost there:")
    if not any(isinstance(term, F.SoretTerm) for term in drift_terms):
        print("  - there is no Soret term (the drift caused by the temperature gradient)")
    elif not any(isinstance(term, F.ElectromigrationTerm) for term in drift_terms):
        print("  - there is no electromigration term (the drift caused by the electric field)")
    else:
        print(f"  - check the numbers: Q* is {Q_STAR} eV and the hydrogen carries a charge of +1")


def _plot(x, c, x_soret, c_soret, x_ref, c_ref, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(1, color="grey", linestyle=":", label="start (spread evenly)")
    ax.plot(x_soret * 1e3, c_soret, color="tab:orange", label="temperature gradient only")
    ax.plot(x * 1e3, c, linewidth=2, label="your result")
    ax.plot(x_ref * 1e3, c_ref, "k--", alpha=0.7, label="expected with both")
    ax.set_xlabel("Position (mm)        cold side on the left, hot side on the right")
    ax.set_ylabel("Hydrogen concentration")
    ax.set_xlim(0, THICKNESS * 1e3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / filename, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {filename} - click on it to open it.")
