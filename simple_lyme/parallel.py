"""Run independent tasks on several CPUs (joblib), or one after another.

Every task gets the Settings object, and each worker process loads the data once (get_data)."""
import os

_DATA = {}


def get_data(S):
    """The Data object for these settings, loaded once per process."""
    key = (S.cases_file, S.climate_file, S.as_dict().__repr__())
    if key not in _DATA:
        from .data import load_data
        _DATA.clear()
        _DATA[key] = load_data(S)
    return _DATA[key]


def n_workers(S):
    if S.n_jobs and S.n_jobs > 0:
        return int(S.n_jobs)
    return max(1, (os.cpu_count() or 2) - 1)


def pmap(func, tasks, S, label=""):
    """[func(*task) for task in tasks], on several processes when that is worth it."""
    tasks = list(tasks)
    n = n_workers(S)
    if n == 1 or len(tasks) < 2:
        return [func(*t) for t in tasks]
    try:
        from joblib import Parallel, delayed
    except ImportError:                       # joblib missing: run one after another
        return [func(*t) for t in tasks]
    return Parallel(n_jobs=n, backend="loky")(delayed(func)(*t) for t in tasks)
