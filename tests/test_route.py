import random

from src.route.planner import Item, nearest_neighbour, plan_routes, plan_sorties, summarize, total_length, trip_length

BASE = (0.0, 0.0)


def _random_items(n, seed=0):
    rng = random.Random(seed)
    return [Item(rng.uniform(-50, 50), rng.uniform(5, 100), rng.choice([0.5, 1, 2, 3])) for _ in range(n)]


def test_trip_length():
    items = [Item(3, 4, 1), Item(3, 0, 1)]
    assert trip_length([0], items, BASE) == 10.0
    assert trip_length([0, 1], items, BASE) == 5 + 4 + 3
    assert trip_length([], items, BASE) == 0.0


def _check_feasible(trips, items, capacity, battery):
    flat = [i for t in trips for i in t]
    assert len(flat) == len(set(flat)), "item collected twice"
    assert all(len(t) <= capacity for t in trips)
    assert total_length(trips, items, BASE) <= battery + 1e-6


def test_planners_respect_limits():
    items = _random_items(60)
    for capacity, battery in [(5, 300.0), (10, 800.0), (3, 50.0)]:
        for planner in (nearest_neighbour, plan_routes):
            _check_feasible(planner(items, BASE, capacity, battery), items, capacity, battery)


def test_collects_everything_when_budget_allows():
    items = _random_items(20, seed=3)
    for planner in (nearest_neighbour, plan_routes):
        trips = planner(items, BASE, capacity=50, battery_range=1e6)
        assert sorted(i for t in trips for i in t) == list(range(20))


def test_planner_prefers_reward_under_tight_budget():
    # two items at the same distance: the planner must take the valuable one
    items = [Item(0, 10, 0.5), Item(0.1, 10, 3.0)]
    trips = plan_routes(items, BASE, capacity=1, battery_range=20.5)
    assert trips == [[1]]


def test_planner_not_worse_than_nearest_neighbour_on_reward():
    for seed in range(5):
        items = _random_items(80, seed)
        nn = summarize(nearest_neighbour(items, BASE, 8, 600.0), items, BASE)
        ours = summarize(plan_routes(items, BASE, 8, 600.0), items, BASE)
        assert ours["reward_collected"] >= nn["reward_collected"]


def test_sorties_collect_everything_reachable():
    items = _random_items(70, seed=7) + [Item(0, 5000, 1.0)]  # last one is out of range
    for planner in (nearest_neighbour, plan_routes):
        sorties, left = plan_sorties(planner, items, BASE, capacity=6, battery_range=400.0)
        flat = [i for s in sorties for t in s for i in t]
        assert sorted(flat) == list(range(70)) and left == [70]
        for s in sorties:
            _check_feasible(s, items, 6, 400.0)
        assert len(sorties) > 1


def test_unreachable_item_is_skipped():
    items = [Item(0, 1000, 5.0), Item(0, 5, 1.0)]
    for planner in (nearest_neighbour, plan_routes):
        assert planner(items, BASE, capacity=5, battery_range=100.0) == [[1]]
