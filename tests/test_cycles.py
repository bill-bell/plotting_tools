"""Analysis-cycle helpers and the named cycle hours."""
import numpy as np
import pandas as pd

import plotting_tools as pt


def test_cycle_hours():
    assert pt.MLS_CYCLE_HOURS == (9, 21)
    assert pt.EDA_CYCLE_HOURS == (0, 12)


def test_cycle_int_scalar_and_array():
    assert pt.cycle_int(20060102, 213000) == 2006010221
    assert pt.cycle_int(20060102, 0) == 2006010200
    out = pt.cycle_int(np.array([20060102, 20060103]), np.array([210000, 3600]))
    assert out.dtype == np.int64
    assert out.tolist() == [2006010221, 2006010300]
    # broadcast one time over several dates; float64 input from an ODB column
    out = pt.cycle_int(np.array([20060102.0, 20060103.0]), 120000)
    assert out.tolist() == [2006010212, 2006010312]


def test_time_to_cycle_is_the_inverse_of_cycle_int():
    time = np.array(['2006-01-02T21:00', '2005-12-31T09:30', '2006-03-01T00:00'],
                    dtype='datetime64[ns]')
    cycle = pt.time_to_cycle(time)
    assert cycle.dtype == np.int64
    assert cycle.tolist() == [2006010221, 2005123109, 2006030100]
    date = np.array([20060102, 20051231, 20060301])
    assert np.array_equal(cycle, pt.cycle_int(date, np.array([210000, 93000, 0])))
    assert np.array_equal(pd.to_datetime(cycle.astype(str), format='%Y%m%d%H'),
                          pd.DatetimeIndex(time).floor('h'))
