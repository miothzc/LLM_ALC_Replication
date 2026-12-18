from itertools import combinations
import math
import random

from .actions import signature
from .serialization import digest


def _proposal(action, reason, focus=(), intensity=1.):
    return dict(action=action, focus_orders=sorted(focus), intensity=intensity,
                reason=reason, evidence=[])


def merge_opportunities(instance, state, rows):
    if "batches" not in state["p"]:
        return {"route_merge": False, "batch_merge_orders": []}
    orders = instance["orders"]
    trips = state["actual"]["delivery"]["trips"]
    trip_for_order = {o: j for j, trip in enumerate(trips) for o in trip["orders"]}
    max_payload = max(v["capacity"] for v in instance["vehicles"])

    def cluster(row):
        x, y = row["location"]
        return int((math.atan2(y, x) + math.pi) / (math.pi / 2)) % 4, int(row["ready"] / 2)

    route_merge = any(
        trip_for_order[i] != trip_for_order[j] and cluster(rows[i]) == cluster(rows[j])
        and rows[i]["quantity"] + rows[j]["quantity"] <= max_payload
        for i, j in combinations(range(len(rows)), 2)
    )
    capacities = {w["product"]: min(max(m["capacity"] for m in stage) for stage in w["stages"])
                  for w in instance["workshops"]}
    targets = set()

    for first, second in zip(state["p"]["batches"], state["p"]["batches"][1:]):
        product = first["product"]
        if product == second["product"] and first["quantity"] + second["quantity"] <= capacities[product]:
            targets.add(orders[second["orders"][0]]["id"])
    return {"route_merge": route_merge, "batch_merge_orders": sorted(targets)[:6]}


def random_proposal(context, stream_key):
    rng = random.Random(digest([stream_key, context["round"]]))
    action = rng.choice(context["allowed_actions"])
    if action in {"kit_sync", "urgent_split", "batch_merge"}:
        order_ids = sorted(row["order_id"] for row in context["business_report"]["all_orders"])
        focus = rng.sample(order_ids, rng.randint(1, min(6, len(order_ids))))
    else:
        focus = []
    intensity = rng.choice((.5, 1.)) if action == "kit_sync" else 1.
    return _proposal(action, "Uniform random draw from the admissible action types.", focus, intensity)


def _record_rank(trial):
    def numeric(key):
        return float("inf") if trial[key] is None else trial[key]
    return (not trial["local_valid"], not trial["physical_feasible"], numeric("normalized_violation"), numeric("score"))


def _cooling(proposal, events, k):
    attempts = []
    for event in reversed(events):
        if event["phase"] != events[-1]["phase"]:
            break
        previous = event["proposal"]
        if signature(previous) != signature(proposal):
            continue
        gate = event["gate"]
        attempts.append((event["round"], _record_rank(gate["proposal_trial"]) < _record_rank(gate["paired_reference"])))
        if len(attempts) == 2:
            break
    return len(attempts) == 2 and k - attempts[0][0] <= 3 and not any(improved for _, improved in attempts)


def rule_proposal(context, events, config):
    report = context["business_report"]
    features = report["features"]
    allowed = context["allowed_actions"]
    phase = context["phase"]
    history = [e for e in events if e["phase"] == phase]
    options = []

    def focused(action, key):
        rows = sorted(report["all_orders"], key=lambda r: (-r[key], r["order_id"]))
        return _proposal(action, "Focus on the largest observed " + key + ".",
                         [row["order_id"] for row in rows[:6] if row[key] > 0])

    if phase == "structure":
        if features["tardiness_cost"] > 0:
            options.append(focused("urgent_split", "tardiness_cost"))
        own = features["mean_own_kit_wait_hours"]
        other = features["mean_other_kit_wait_hours"]
        if other >= config.rule_wait_threshold and other >= own:
            options.append(focused("urgent_split", "other_kit_wait"))
        if own >= config.rule_wait_threshold:
            options.append(focused("kit_sync", "own_kit_wait"))
        opportunities = report["merge_opportunities"]
        if opportunities["route_merge"]:
            options.append(_proposal("route_merge", "Capacity-compatible orders in the same dispatch cluster occupy separate trips."))
        if opportunities["batch_merge_orders"]:
            options.append(_proposal("batch_merge", "Adjacent same-product batches fit a common processing assignment.",
                                     opportunities["batch_merge_orders"]))

    if history:
        last = history[-1]["metrics"]
        primal, dual = last["primal_residual_scaled"], last["dual_residual_scaled"]
        if primal > config.adaptive_residual_ratio * max(1e-12, dual):
            options.append(_proposal("rho_up", "The primal residual exceeds the residual-balance threshold."))
        if dual > config.adaptive_residual_ratio * max(1e-12, primal):
            options.append(_proposal("rho_down", "The dual residual exceeds the residual-balance threshold."))
    window = history[-config.rule_stall_window:]
    if len(window) == config.rule_stall_window:
        def indicator(event):
            m = event["metrics"]
            return max(m["coupling_max_hours"] / config.coupling_tolerance_hours,
                       m["target_movement_hours"] / config.target_tolerance_hours,
                       m["replay_change_hours"] / config.replay_tolerance_hours)
        trace = [indicator(e) for e in window]
        if min(trace) > 1 and trace[-1] >= .99 * trace[0]:
            options.append(_proposal("rho_up", "Coordination indicators remain above tolerance with less than one percent improvement."))

    for proposal in options:
        if proposal["action"] in allowed and (not history or not _cooling(proposal, history, context["round"])):
            return proposal
    return _proposal("keep", "The rule has no admissible active adjustment at this iteration.")
