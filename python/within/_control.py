"""What a :class:`within.Control` collects: its ``timings`` and its ``history``."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class Timings:
    """Seconds each part of the calls a ``Control`` was passed to took.

    A part that did not run took 0. Columns that run at once count once. Parts hold
    others, so they do not add up to ``total``: ``setup`` holds ``design`` and
    ``diagonal`` or ``schwarz``; ``solve`` holds ``rhs``, ``lsmr``, ``fit`` and
    ``escalation``.

    Attributes:
        total: The calls: one-shot solves, and a ``Solver``'s setup and solves.
        setup: The design built and reduced, and its first preconditioner.
        design: The design built from the caller's columns; 0 for a ``Design``.
        diagonal: Diagonal preconditioners built.
        schwarz: Schwarz preconditioners built, in a setup or an escalation.
        solve: Solves, their escalations included.
        rhs: Responses checked, weighted and reduced to the system LSMR iterates on.
        lsmr: LSMR.
        fit: Coefficients and demeaned responses read off LSMR's solutions.
        escalation: Solves that stalled building the next preconditioner.
    """

    total: float = 0.0
    setup: float = 0.0
    design: float = 0.0
    diagonal: float = 0.0
    schwarz: float = 0.0
    solve: float = 0.0
    rhs: float = 0.0
    lsmr: float = 0.0
    fit: float = 0.0
    escalation: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class History:
    """Every iteration of every column a ``Control(history=True)`` heard: arrays of one
    length, sorted by solve, column and iteration.

    ``pandas.DataFrame(dataclasses.asdict(history))`` is a row per column and iteration.

    Attributes:
        solve: Which of the solves the ``Control`` was passed to, from 0.
        column: The response's column in ``Y``.
        iteration: The column's iterations so far in this solve, from 1. Two rare exits break
            the count: an iteration that breaks down has no entry, and columns that overflow
            together go on alone from the iterations they had before.
        preconditioner: ``"none"``, ``"diagonal"`` or ``"schwarz"``.
        backward_error: The estimated backward error, which the solve stops on at ``tol``.
            It and ``normal_eq`` are in the preconditioner's metric, so they jump where the
            preconditioner changes; an audit can also rescale ``backward_error``.
        normal_eq: The estimated relative normal-equation residual; the last is usually the
            result's ``residual``.
        residual_norm: ``‖r‖`` of the weighted system, measured where ``audited``, else
            estimated. It levels off at what the effects do not explain, not at 0.
        audited: Whether an audit measured this iterate; an earlier one than the column's
            last did not stop it.
    """

    solve: NDArray[np.int64]
    column: NDArray[np.int64]
    iteration: NDArray[np.int64]
    preconditioner: NDArray[np.str_]
    backward_error: NDArray[np.float64]
    normal_eq: NDArray[np.float64]
    residual_norm: NDArray[np.float64]
    audited: NDArray[np.bool_]
