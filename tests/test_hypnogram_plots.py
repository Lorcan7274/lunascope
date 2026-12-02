from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from lunascope.components.plts import hypno, hypno_density
from lunascope.components.soappops import SoapPopsMixin


def test_hypnogram_stage_segments_keep_elapsed_intervals():
    ax = Figure().subplots()
    intervals = [[30, 60], [90, 95], [95, 100]]

    hypno(['W', 'N2', 'R'], ax=ax, intervals=intervals, total_seconds=120)

    assert ax.get_xlim() == (0, 120)
    segments = [list(line.get_xdata()) for line in ax.lines if line.get_zorder() == 3]
    assert segments == intervals
    transitions = [list(line.get_xdata()) for line in ax.lines if line.get_linewidth() == 1]
    assert transitions == [[95, 95]]


def test_hypnodensity_keeps_masked_and_missing_epochs_blank():
    ax = Figure().subplots()
    intervals = [[30, 35], [35, 40], [40, 45], [45, 50], [60, 65]]
    probs = pd.DataFrame({'PP_W': [1, 0.75, np.nan, 0.5, 0.25]})

    hypno_density(probs, ax, intervals=intervals, total_seconds=90)

    assert ax.get_xlim() == (0, 90)
    # Each contiguous run has its own stack of posterior polygons.
    wake_areas = [area.get_paths()[0].vertices for area in ax.collections[4::5]]
    assert [(v[:, 0].min(), v[:, 0].max()) for v in wake_areas] == [(30, 40), (45, 50), (60, 65)]
    assert [v[:, 1].max() for v in wake_areas] == [1, 0.5, 0.25]


@pytest.mark.parametrize(('mode', 'result_epochs', 'expected'), [
    ('stage', [1, 2], [[30, 60], [120, 150]]),
    ('hypno', [7, 25], [[30, 35], [120, 125]]),
])
def test_pops_maps_output_epochs_to_elapsed_intervals(mode, result_epochs, expected):
    tables = {
        'EPOCH': pd.DataFrame({'E': [2, 5], 'E1': [1, 2], 'START': [30, 120], 'STOP': [60, 150]}),
        'RUN_POPS': pd.DataFrame({'E': result_epochs, 'START': ['23:59:30', '00:01:00'], 'PRED': ['W', 'N2']}),
    }
    p = SimpleNamespace(
        eval_lunascope=lambda command: None,
        table=lambda command, strata: tables[command],
        strata=lambda: None,
    )

    df, _, _ = SoapPopsMixin()._derive_pops(p, 'EEG', '', 's2a', '', False, mode)

    assert df[['START', 'STOP']].values.tolist() == expected
    assert df.PRED.tolist() == ['W', 'N2']
