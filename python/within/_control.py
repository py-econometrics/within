"""What a :class:`within.Control` collects: its ``timings``."""

from dataclasses import dataclass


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
