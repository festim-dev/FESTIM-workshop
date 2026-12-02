"""
SOLUTION 4 - Species and reactions
==================================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

import festim as F
from helpers import mobile_H, solve_plot_and_check, wall

# Trapped hydrogen does not diffuse.
trapped_H = F.Species("trapped_H", mobile=False)

# FESTIM works out the empty traps by itself: 5e25 in total, minus the full ones.
empty_traps = F.ImplicitSpecies(n=5e25, others=[trapped_H])

trapping = F.ArrheniusReaction(
    reactant=[mobile_H, empty_traps],
    product=[trapped_H],
    k_0=9e-17,
    E_k=0.39,
    p_0=1e13,
    E_p=1.2,
    volume=wall,
)

solve_plot_and_check(trapped_H, trapping, filename="expected_result.png")
