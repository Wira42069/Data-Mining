"""Small helpers shared by the scripts."""
from joblib.externals.loky import get_reusable_executor


def release_workers() -> None:
    """
    Shut down the pool of parallel worker processes that scikit-learn keeps alive.

    Each worker holds a few hundred MB. Releasing them after a cross-validation
    step leaves memory free for plotting on machines with little spare RAM.
    """
    get_reusable_executor().shutdown(wait=True)
