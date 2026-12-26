"""Cross-stage invariants. No live data downloads."""
import sqlite3
from pathlib import Path

import numpy as np
from src.data import origin_universe, cancellation_events
from src.simulate import simulate


def test_origin_membership_ignores_later_reactivation():
    gross = np.zeros((2, 104))
    gross[0] = 2
    gross[1, :28] = 1
    a = origin_universe(gross, [], np.ones(2), 52)
    assert origin_universe(gross, [], np.ones(2), 77)[0].tolist() == [0]
    gross[1, 75] = 1
    b = origin_universe(gross, [], np.ones(2), 52)
    assert origin_universe(gross, [], np.ones(2), 77)[0].tolist() == [0, 1]
    assert a[0].tolist() == [0, 1]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_unfilled_orders_create_no_returns():
    demand = np.array([[10., 5.]])
    m = simulate(demand, demand * 0, np.zeros(1), np.ones(1),
                 init_oh=np.zeros(1), returns=np.array([[0., 10.]]))
    assert m['total_returns'] == 0 and m['end_oh'][0] == 0


def test_return_uses_original_week_across_validation_boundary():
    events = cancellation_events([(8, 90, 91, 6.), (8, 90, 92, 4.)], [8])
    a = simulate(np.array([[10.]]), np.zeros((1, 1)), np.zeros(1), np.ones(1),
                 init_oh=np.array([5.]), week_start=90, return_events=events)
    # Even with other stock available in the test period, only 50% can return.
    b = simulate(np.array([[100., 0.]]), np.zeros((1, 2)), np.zeros(1), np.ones(1),
                 init_oh=np.array([100.]), week_start=91, return_events=events,
                 prior_fill_rates=a['fill_rates'])
    np.testing.assert_allclose(b['restocked'], [[3, 2]])
    assert b['end_oh'][0] == 5


def test_sql_display_cutoff_preserves_history():
    sql = (Path(__file__).resolve().parents[1] / 'sql/queries.sql').read_text()
    q = sql.split('--3 ')[1].split('\n', 1)[1].split(';')[0]
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE weekly_flow(sku, week_idx, gross_demand)')
        db.executemany('INSERT INTO weekly_flow VALUES(?,?,?)',
                       [('A', w, w) for w in range(82, 91)])
        assert db.execute(q).fetchone() == ('A', 85, 85, 83.0)


def test_initial_stock_uses_pre_validation_forecast_and_buffer():
    a = simulate(np.array([[10.]]), np.zeros((1, 1)), np.array([[500.]]),
                 np.ones(1), init_cum_forecast=np.array([1.]), init_safety_stock=np.array([2.]))
    assert a['total_filled'] == 3
