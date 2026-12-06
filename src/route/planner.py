"""Collection route planning for a SIMULATED robot.

The robot starts at a base, carries at most `capacity` items per trip (it
returns to base to empty its bin), and can travel at most `battery_range` metres
in total. It cannot collect everything when the budget is short, so it chooses:
an orienteering problem with capacity (multi-trip prize collecting).

Two planners, both returning a list of trips (each a list of item indices):
- nearest_neighbour: baseline. Always go to the closest uncollected item.
- plan_routes: greedy insertion by reward per extra metre, then 2-opt on each
  trip, then a final insertion pass to spend leftover battery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Item:
    x: float
    y: float
    reward: float


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def trip_length(trip: list[int], items: list[Item], base: tuple[float, float]) -> float:
    if not trip:
        return 0.0
    pts = [base] + [(items[i].x, items[i].y) for i in trip] + [base]
    return sum(dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))


def total_length(trips: list[list[int]], items: list[Item], base: tuple[float, float]) -> float:
    return sum(trip_length(t, items, base) for t in trips)


def summarize(trips, items, base) -> dict:
    collected = [i for t in trips for i in t]
    return {"trips": len([t for t in trips if t]), "items_collected": len(collected),
            "reward_collected": round(sum(items[i].reward for i in collected), 3),
            "distance_m": round(total_length(trips, items, base), 1)}


# ---------------------------------------------------------------- baseline

def nearest_neighbour(items: list[Item], base: tuple[float, float], capacity: int,
                      battery_range: float) -> list[list[int]]:
    left = set(range(len(items)))
    trips: list[list[int]] = []
    used = 0.0
    while left:
        trip: list[int] = []
        pos = base
        while left and len(trip) < capacity:
            nxt = min(left, key=lambda i: (dist(pos, (items[i].x, items[i].y)), i))
            p = (items[nxt].x, items[nxt].y)
            # going there and then home must still fit in the battery
            if used + dist(pos, p) + dist(p, base) > battery_range:
                break
            used += dist(pos, p)
            trip.append(nxt)
            left.discard(nxt)
            pos = p
        if not trip:
            break
        used += dist(pos, base)
        trips.append(trip)
    return trips


# ---------------------------------------------------------------- planner

def _two_opt(trip: list[int], items: list[Item], base) -> list[int]:
    best = trip[:]
    improved = True
    while improved and len(best) > 2:
        improved = False
        for a in range(len(best) - 1):
            for b in range(a + 1, len(best)):
                cand = best[:a] + best[a:b + 1][::-1] + best[b + 1:]
                if trip_length(cand, items, base) < trip_length(best, items, base) - 1e-9:
                    best, improved = cand, True
    return best


def _best_insertion(trips, items, base, i, capacity):
    """Cheapest place to insert item i: (extra metres, trip index, position). New trip allowed."""
    p = (items[i].x, items[i].y)
    best = (2 * dist(base, p), len(trips), 0)  # a new trip of its own
    for t, trip in enumerate(trips):
        if len(trip) >= capacity:
            continue
        pts = [base] + [(items[j].x, items[j].y) for j in trip] + [base]
        for k in range(len(pts) - 1):
            extra = dist(pts[k], p) + dist(p, pts[k + 1]) - dist(pts[k], pts[k + 1])
            if extra < best[0]:
                best = (extra, t, k)
    return best


def plan_routes(items: list[Item], base: tuple[float, float], capacity: int,
                battery_range: float) -> list[list[int]]:
    trips: list[list[int]] = []
    left = set(range(len(items)))

    def fill():
        nonlocal trips
        used = total_length(trips, items, base)
        while left:
            choice = None
            for i in left:
                extra, t, k = _best_insertion(trips, items, base, i, capacity)
                if used + extra > battery_range + 1e-9:
                    continue
                ratio = items[i].reward / max(extra, 1e-6)
                if choice is None or ratio > choice[0] or (ratio == choice[0] and i < choice[1]):
                    choice = (ratio, i, extra, t, k)
            if choice is None:
                return
            _, i, extra, t, k = choice
            if t == len(trips):
                trips.append([i])
            else:
                trips[t].insert(k, i)
            used += extra
            left.discard(i)

    fill()
    trips = [_two_opt(t, items, base) for t in trips]
    fill()  # 2-opt may have freed battery
    return [t for t in trips if t]


# ---------------------------------------------------------------- several sorties

def plan_sorties(planner, items: list[Item], base: tuple[float, float], capacity: int,
                 battery_range: float, max_sorties: int = 1000) -> tuple[list[list[list[int]]], list[int]]:
    """Collect everything over several sorties, recharging at base in between.

    Each sortie is one battery charge: a list of trips planned by `planner` on the
    items not yet collected. Returns (sorties, unreachable item indices). An item is
    unreachable when even a round trip to it alone exceeds one battery charge.
    """
    unreachable = [i for i, it in enumerate(items) if 2 * dist(base, (it.x, it.y)) > battery_range]
    left = [i for i in range(len(items)) if i not in set(unreachable)]
    sorties: list[list[list[int]]] = []
    while left and len(sorties) < max_sorties:
        sub = [items[i] for i in left]
        trips = planner(sub, base, capacity, battery_range)
        trips = [[left[j] for j in t] for t in trips if t]
        if not trips:
            break
        sorties.append(trips)
        taken = {i for t in trips for i in t}
        left = [i for i in left if i not in taken]
    return sorties, unreachable + left
