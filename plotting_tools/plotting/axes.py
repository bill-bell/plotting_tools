"""Secondary (pressure, height, model-level) and log-pressure y axes for
model-level figures.
"""

import numpy as np
from matplotlib.ticker import (FixedLocator, FixedFormatter, NullLocator)

from ..levels import (DEFAULT_PRESSURE_TICKS, DEFAULT_HEIGHT_TICKS,
                      DEFAULT_LEVEL_TICKS, load_l137)
from ..interpolation import _interp_funcs, pressure_to_ml

__all__ = [
    'add_secondary_pl',
    'add_secondary_hl',
    'set_primary_pl',
    'add_secondary_ml',
]


def _add_secondary(ax, primary, secondary, ticks, label, fontsize,
                   ticklabelsize, log=False):
    """Attach a secondary right y-axis mapping model level -> ``secondary``."""
    forward, inverse = _interp_funcs(primary, secondary, log_y=log)
    ax2 = ax.secondary_yaxis('right', functions=(forward, inverse))
    ax2.set_ylabel(label, fontsize=fontsize)
    ax2.yaxis.set_major_locator(FixedLocator(ticks))
    ax2.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    # The functional scale would otherwise add its own minor ticks, which land
    # between the fixed labels and read as noise (e.g. a stray '3x10^1').
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.tick_params(labelsize=ticklabelsize)
    return ax2


def add_secondary_pl(ax, l137=None, pressure_ticks=None,
                     fontsize=8, ticklabelsize=7, pressure_var='pf'):
    """Add a pressure [hPa] scale on the right y-axis of ``ax``.

    Assumes the primary y-axis is the model/hybrid level (1..137). ``l137`` is
    the level table from :func:`load_l137` (loaded on demand if ``None``).

    ``pressure_var`` selects the column of the L137 table defining the
    level <-> pressure relation: ``'pf'`` (full-level pressure, where the model
    variables actually live -- the default) or ``'ph'`` (half-level pressure).
    The mapping is interpolated in log(pressure).
    """
    if l137 is None:
        l137 = load_l137()
    if pressure_ticks is None:
        pressure_ticks = DEFAULT_PRESSURE_TICKS
    return _add_secondary(ax, l137['ml'].values, l137[pressure_var].values,
                          pressure_ticks, 'Pressure [hPa]',
                          fontsize, ticklabelsize, log=True)


def add_secondary_hl(ax, l137=None, height_ticks=None,
                     fontsize=8, ticklabelsize=7, primary_var='ml'):
    """Add a geometric height [km] scale on the right y-axis of ``ax``.

    ``l137`` is the level table from :func:`load_l137` (loaded on demand if
    ``None``). ``primary_var`` is the L137 column the primary y-axis holds:
    ``'ml'`` (the model/hybrid level, 1..137 -- the default) or ``'pf'``/``'ph'``
    when the primary axis is pressure [hPa] instead.
    """
    if l137 is None:
        l137 = load_l137()
    if height_ticks is None:
        height_ticks = DEFAULT_HEIGHT_TICKS
    return _add_secondary(ax, l137[primary_var].values,
                          l137['geom_alt_km'].values,
                          height_ticks, 'Height [km]',
                          fontsize, ticklabelsize)


def set_primary_pl(ax, l137=None, pressure_ticks=None, pressure_var='pf',
                   fontsize=9, ticklabelsize=None, ylabel='Pressure [hPa]'):
    """Label the primary y-axis of ``ax`` in pressure [hPa].

    Assumes the y data is the model/hybrid level, and *keeps* that spacing --
    only the ticks change, placed at the levels the pressures correspond to.
    Pressure therefore reads as the main axis without stretching the panel the
    way a log-pressure axis would, and the levels stay evenly spaced.

    Pair it with :func:`add_secondary_ml` to keep the model level available on
    the right-hand side.
    """
    if pressure_ticks is None:
        pressure_ticks = DEFAULT_PRESSURE_TICKS
    pos = pressure_to_ml(pressure_ticks, l137, pressure_var=pressure_var)
    ax.yaxis.set_major_locator(FixedLocator(pos))
    ax.yaxis.set_major_formatter(
        FixedFormatter([('%g' % t) for t in pressure_ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    if ticklabelsize is not None:
        ax.tick_params(axis='y', labelsize=ticklabelsize)
    return ylabel


def add_secondary_ml(ax, l137=None, level_ticks=None,
                     fontsize=8, ticklabelsize=7):
    """Add a model-level scale on the right y-axis of ``ax``.

    The companion of :func:`set_primary_pl`: the y data is already the model
    level, so this is an identity mapping -- it just puts a labelled level
    scale back on the right once the left axis has been relabelled in pressure.
    ``l137`` is accepted for symmetry with the other helpers and not needed.
    """
    if level_ticks is None:
        level_ticks = DEFAULT_LEVEL_TICKS
    ax2 = ax.secondary_yaxis('right', functions=(lambda v: v, lambda v: v))
    ax2.set_ylabel('model level', fontsize=fontsize)
    ax2.yaxis.set_major_locator(FixedLocator(level_ticks))
    ax2.yaxis.set_major_formatter(
        FixedFormatter([str(t) for t in level_ticks]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.tick_params(labelsize=ticklabelsize)
    return ax2


# Each function takes a dict {label: data} (any number of experiments, the
# insertion order is the column / legend order) and returns the Figure.

def _auto_pressure_ticks(pmin, pmax):
    """Ticks 1, 2, 5 x 10^k [hPa] inside ``pmin`` to ``pmax``."""
    ticks = []
    for k in range(int(np.floor(np.log10(pmin))), int(np.ceil(np.log10(pmax))) + 1):
        ticks += [m * 10.0 ** k for m in (1, 2, 5)]
    return [t for t in ticks if pmin <= t * (1 + 1e-9) and t <= pmax * (1 + 1e-9)]


def _log_pressure_axis(ax, pmin, pmax, ticks=None):
    """Log pressure y axis, ``pmin`` at the top, labelled ticks inside the range.

    ``ticks`` [hPa] default to 1, 2, 5 x 10^k inside the range.
    """
    from matplotlib.ticker import NullFormatter
    if ticks is None:
        ticks = _auto_pressure_ticks(pmin, pmax)
    ax.set_yscale('log')
    ax.set_ylim(pmax, pmin)
    shown = [t for t in ticks if pmin <= t <= pmax]
    ax.set_yticks(shown)
    ax.set_yticklabels([f'{t:g}' for t in shown])
    ax.yaxis.set_minor_formatter(NullFormatter())
