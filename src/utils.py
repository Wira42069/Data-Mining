"""Small helpers shared by the scripts."""
from concurrent.futures.process import BrokenProcessPool

from joblib.externals.loky import get_reusable_executor

from . import config


def release_workers() -> None:
    """
    Shut down the pool of parallel worker processes that scikit-learn keeps alive.

    Each worker holds a few hundred MB. Releasing them after a cross-validation
    step leaves memory free for plotting on machines with little spare RAM.
    """
    get_reusable_executor().shutdown(wait=True)


def with_retry(task, label: str):
    """
    Run task(n_jobs) with config.N_JOBS parallel workers. If a worker process dies
    (on Windows this usually means the machine ran out of memory), free the workers
    and run the same task again in a single process.
    """
    try:
        return task(config.N_JOBS)
    except (BrokenProcessPool, MemoryError) as err:
        print(f"  {label}: a worker process failed ({type(err).__name__}); retrying in one process")
        release_workers()
        return task(1)
