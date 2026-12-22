"""A forked child can solve after its parent has: it inherits the thread pools, not their threads."""

from __future__ import annotations

import multiprocessing
import subprocess
import sys
import textwrap

import pytest

# Runs in its own interpreter, so the fork sees only the threads within started.
_FORK_PROBE = textwrap.dedent(
    """
    import multiprocessing
    import pickle
    import sys

    import numpy as np
    import within

    threads, unpickle_only = eval(sys.argv[1])
    levels = np.arange(200, dtype=np.uint32)
    categories = np.asfortranarray(np.column_stack([levels % 10, levels % 7]))
    y = np.sin(levels * 0.1)


    def solve():
        return within.solve(categories, y, threads=threads)


    def child():
        sys.exit(solve().x.tobytes() != expected)


    if unpickle_only:
        # Decoding starts the global pool too.
        additive = within.PreconditionerConfig.Additive()
        solver = within.Solver(categories, preconditioner=additive, threads=1)
        pickle.loads(pickle.dumps(solver.preconditioner))
        expected = within.solve(categories, y, threads=1).x.tobytes()
    else:
        expected = solve().x.tobytes()
    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(20)
    if process.is_alive():
        process.kill()
        process.join()
        sys.exit("the forked child hung")
    sys.exit(process.exitcode and f"the forked child exited {process.exitcode}")
    """
)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="needs fork"
)
@pytest.mark.parametrize(
    ("threads", "unpickle_only"), [(1, False), (2, False), (None, False), (None, True)]
)
def test_a_forked_child_solves_as_its_parent_did(threads, unpickle_only) -> None:
    probe = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            _FORK_PROBE,
            repr((threads, unpickle_only)),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
