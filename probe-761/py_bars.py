"""A shared batch heard at a level on a terminal: py_bars.py <rows> <columns> <level>."""

import logging
import sys

import within
from py_time import problem

logging.basicConfig(
    level=int(sys.argv[3]), format="%(levelname)s %(name)s: %(message)s"
)
categories, y = problem(int(sys.argv[1]), int(sys.argv[2]))
within.solve_batch(categories, y, threads=2)
