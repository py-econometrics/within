"""A forked child can solve after its parent has: it inherits the thread pools, not their threads."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import textwrap

import pytest

# Runs in its own interpreter, so the pools it forks with are the ones it started itself.
_FORK_PROBE = textwrap.dedent(
    """
    import multiprocessing
    import sys

    import numpy as np
    import within

    threads = eval(sys.argv[1])
    levels = np.arange(200, dtype=np.uint32)
    categories = np.asfortranarray(np.column_stack([levels % 10, levels % 7]))
    y = np.sin(levels * 0.1)


    def solve(threads):
        return within.solve(categories, y, threads=threads).x.tobytes()


    def child():
        sys.exit(solve(threads) != expected)


    solve(threads)
    expected = solve(1)
    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(20)
    exitcode = process.exitcode
    process.kill()
    process.join()
    if exitcode != 0:
        sys.exit(f"the forked child's exit code: {exitcode} (None: it hung)")
    """
)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="needs fork"
)
@pytest.mark.parametrize("threads", [1, 2, None])
def test_a_forked_child_solves_as_its_parent_did(threads) -> None:
    probe = subprocess.run(
        [sys.executable, "-c", _FORK_PROBE, repr(threads)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr


_FORK_WHILE_LOGGING = textwrap.dedent(
    """
    import logging
    import os
    import signal
    import sys

    import numpy as np
    import within

    levels = np.arange(200, dtype=np.uint32)
    categories = np.asfortranarray(np.column_stack([levels % 10, levels % 7]))
    children = []


    def fork_once(record):
        if not children:
            children.append(os.fork())
            if children[0] == 0:
                signal.alarm(20)
        return False


    logger = logging.getLogger("within")
    logger.setLevel(logging.DEBUG)
    logger.addFilter(fork_once)
    within.solve(categories, np.sin(levels * 0.1), threads=2)
    if children[0] == 0:
        within.solve(categories, np.sin(levels * 0.1), threads=2)
        os._exit(0)
    sys.exit(os.waitpid(children[0], 0)[1] != 0)
    """
)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_while_a_call_logs_solves_again() -> None:
    """The call it was forked from ends in the child too, with a pool whose threads are not there."""
    subprocess.run([sys.executable, "-c", _FORK_WHILE_LOGGING], check=True, timeout=60)
