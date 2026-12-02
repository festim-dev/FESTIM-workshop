"""
SOLUTION 6 - Temperature
========================

One possible answer to challenge.py.
Running it writes expected_result.png, the plot that is saved next to this file.
"""

from helpers import solve_plot_and_check

# A temperature that changes with time is written as a function of t (in seconds).
temperature = lambda t: 300 + 2 * t

solve_plot_and_check(temperature, filename="expected_result.png")
