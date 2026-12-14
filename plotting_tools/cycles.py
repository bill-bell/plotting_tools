"""Analysis cycles: the ``YYYYMMDDHH`` integer, and the named cycle hours."""

import numpy as np
import pandas as pd

__all__ = [
    'MLS_CYCLE_HOURS',
    'EDA_CYCLE_HOURS',
    'cycle_int',
    'time_to_cycle',
]


#: Analysis hours (UTC) of the 12-h EDA windows 21-09 and 09-21 UTC that the
#: MLS retrievals are made for.
MLS_CYCLE_HOURS = (9, 21)

#: Analysis hours (UTC) of the 12-h EDA cycles of the per-member ODB files.
EDA_CYCLE_HOURS = (0, 12)


def cycle_int(date, time):
    """Analysis cycle ``YYYYMMDDHH`` of ODB ``andate`` / ``antime``.

    Parameters
    ----------
    date : int or array of int
        Date ``YYYYMMDD``.
    time : int or array of int
        Time ``HHMMSS`` (minutes and seconds are dropped).

    Returns
    -------
    numpy.int64 or numpy.ndarray of int64
        ``date * 100 + time // 10000``, element-wise, of the shape of the
        broadcast inputs.
    """
    date = np.asarray(date, dtype=np.int64)
    time = np.asarray(time, dtype=np.int64)
    out = date * 100 + time // 10000
    return out if out.ndim else out[()]


def time_to_cycle(time):
    """Analysis cycle ``YYYYMMDDHH`` (int64 array) of an array of datetimes.

    Minutes and seconds are dropped, as in :func:`cycle_int`.
    """
    stamp = pd.DatetimeIndex(time)
    return (stamp.year * 1000000 + stamp.month * 10000 + stamp.day * 100
            + stamp.hour).to_numpy(dtype=np.int64)
