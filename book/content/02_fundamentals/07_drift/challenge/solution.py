"""
SOLUTION 7 - Drift terms
========================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import H, potential, solve_plot_and_check, wall

# Drift caused by the temperature gradient
soret = F.SoretTerm(species=H, Q_star=0.2, subdomain=wall)

# Drift caused by the electric field
electric = F.ElectromigrationTerm(species=H, charge=1, potential=potential, subdomain=wall)

# Several drift terms simply go in the same list
drift_terms = [soret, electric]

solve_plot_and_check(drift_terms, filename="expected_result.png")
