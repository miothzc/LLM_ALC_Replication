from copy import deepcopy
import math
import numpy as np
from .backend.operations import order_ready

ACTIONS = ("keep", "kit_sync", "urgent_split", "route_merge", "batch_merge", "rho_up", "rho_down")
CATALOG = {
    "keep": "Continue the local GA and ALNS with unchanged controls and warm starts.",
    "kit_sync": "Seed later completion of early products for selected orders, up to four hours, then solve the local augmented objective.",
    "urgent_split": "Seed separate or earlier delivery of selected orders; route capacity and vehicle reuse remain enforced.",
    "route_merge": "Seed delivery consolidation by spatial quadrant and two-hour readiness bands, then evaluate all costs and constraints.",
    "batch_merge": "Seed merging of same-product production batches for selected orders; machine capacity remains enforced.",
    "rho_up": "Double the penalty within its declared bounds and rescale both scaled multipliers to preserve lambda.",
    "rho_down": "Halve the penalty within its declared bounds and rescale both scaled multipliers to preserve lambda.",
}


def validate(proposal, instance, allowed, *, retain_route_focus=False):
    if not isinstance(proposal, dict) or proposal.get("action") not in allowed:
        raise ValueError("Invalid action")
    focus = proposal.get("focus_orders", [])
    ids = {o["id"] for o in instance["orders"]}
    if not isinstance(focus, list) or len(focus) > 6 or any(x not in ids for x in focus):
        raise ValueError("Invalid focus_orders")
    intensity = proposal.get("intensity", 1.0)
    if isinstance(intensity, bool) or intensity not in (0.5, 1.0):
        raise ValueError("Invalid intensity")
    if not isinstance(proposal.get("reason", ""), str):
        raise ValueError("Invalid reason")
    p = deepcopy(proposal)
    p.update(focus_orders=sorted(set(focus)), intensity=float(intensity))
    if p["action"] in ("keep", "rho_up", "rho_down") or (p["action"] == "route_merge" and not retain_route_focus):
        p["focus_orders"] = []
    return p


def signature(proposal):
    action = proposal["action"]
    return (action, tuple(sorted(proposal.get("focus_orders", [])))
            if action not in ("keep", "rho_up", "rho_down", "route_merge") else (),
            proposal.get("intensity", 1) if action == "kit_sync" else 1)


def penalty(state, action, bounds):
    rho = float(np.clip(state["rho"] * (2 if action == "rho_up" else 0.5 if action == "rho_down" else 1), *bounds))
    factor = state["rho"] / rho
    return rho, np.asarray(state["up"], float) * factor, np.asarray(state["ud"], float) * factor


def transform(instance, state, proposal, bounds):
    p, d = deepcopy(state["p"]), deepcopy(state["d"])
    action = proposal["action"]
    ids = {o["id"]: i for i, o in enumerate(instance["orders"])}
    focus = {ids[x] for x in proposal.get("focus_orders", [])}
    ready = order_ready(instance, state["p"]["inbound"])
    if action == "kit_sync":
        for batch in state["p"]["batches"]:
            relevant = focus.intersection(batch["orders"])
            if relevant:
                gap = max(ready[o] - batch["completion"] for o in relevant)
                leader = batch["orders"][0]
                gene = p["gene"]["shops"][batch["product"]]
                gene["delay"][leader] = min(4., max(0., gene["delay"][leader] + proposal.get("intensity", 1) * max(0, gap)))
    elif action == "batch_merge":
        for shop in p["gene"]["shops"].values():
            for o in focus:
                if o in shop["sequence"]:
                    shop["join"][o] = True
    elif action == "urgent_split":
        gene, old = d["gene"], d["gene"]["sequence"][:]
        for j, o in enumerate(old):
            if o in focus:
                gene["join"][o], gene["delay"][o] = False, 0.
                if j + 1 < len(old):
                    gene["join"][old[j+1]] = False
        gene["sequence"].sort(key=lambda o: (o not in focus, instance["orders"][o]["due"] if o in focus else old.index(o)))
    elif action == "route_merge":
        gene = d["gene"]
        def cluster(o):
            x, y = instance["orders"][o]["location"]
            return (int((math.atan2(y, x) + math.pi) / (math.pi/2)) % 4, int(ready[o]/2))
        gene["sequence"].sort(key=lambda o: (cluster(o), ready[o]))
        previous = None
        for o in gene["sequence"]:
            gene["join"][o] = previous is not None and cluster(o) == cluster(previous)
            previous = o
    rho, up, ud = penalty(state, action, bounds)
    return p, d, rho, up, ud
