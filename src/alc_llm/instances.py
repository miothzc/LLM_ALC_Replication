from copy import deepcopy
import json
import math
from pathlib import Path
import random
from .backend.operations import prepare_instance, decode_production, initial_production, order_ready


def generate_case(seed, n_orders=60, *, warehouse_ratio=0.48, fleet_factor=1.0,
                  due_slack_factor=1.0, production_factor=1.0, spatial_factor=1.0,
                  template_path=None):
    if isinstance(n_orders, bool) or not isinstance(n_orders, int) or n_orders < 1:
        raise ValueError("n_orders must be positive")
    if any(not 0 < v < float("inf") for v in
           (warehouse_ratio, fleet_factor, due_slack_factor, production_factor, spatial_factor)):
        raise ValueError("All operational multipliers must be finite and positive")
    template = Path(template_path) if template_path else Path(__file__).resolve().parents[2]/"configs/demo_template.json"
    raw = json.loads(template.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    horizon = max(48, n_orders*3)
    raw.update(name=f"synthetic_n{n_orders}_s{seed}", data_origin="Seeded synthetic experiment",
               horizon=horizon, time_scale=max(12, n_orders*.8), cost_scale=n_orders*200)
    products, orders = [w["product"] for w in raw["workshops"]], []
    for i in range(n_orders):
        angle, radius = i%4*math.pi/2+rng.uniform(-.2,.2), rng.uniform(8,24)
        quantity = {p: rng.randint(1,4) if rng.random()<.85 else 0 for p in products}
        if not any(quantity.values()):
            quantity[products[0]] = 2
        orders.append(dict(id=f"O{i+1:03d}", release=rng.choice([0,0,1,2]), due=horizon,
                           penalty_per_unit_hour=rng.choice([20,40,60]),
                           location=[round(radius*math.cos(angle),2),round(radius*math.sin(angle),2)], quantities=quantity))
    raw["orders"] = orders
    raw["warehouse_capacity"] = max(1, math.ceil(.48*sum(sum(o["quantities"].values()) for o in orders)))
    base_fleet = deepcopy(raw["vehicles"])
    raw["vehicles"] = [dict(deepcopy(base_fleet[i%len(base_fleet)]), id=f"V{i+1:02d}")
                       for i in range(max(3, math.ceil(n_orders/10)))]
    prepared = prepare_instance(raw)
    baseline = decode_production(prepared, initial_production(prepared))
    ready = order_ready(prepared, baseline["inbound"])
    for order, completion in zip(raw["orders"], ready):
        order["due"] = round(float(completion)+(rng.uniform(5,10)+n_orders*.08)*due_slack_factor, 3)
    raw = scenario_from_base(raw, warehouse_ratio=warehouse_ratio, fleet_factor=fleet_factor,
                             production_factor=production_factor, spatial_factor=spatial_factor)
    raw["generation"] = dict(seed=seed, n_orders=n_orders, warehouse_ratio=warehouse_ratio,
                              fleet_factor=fleet_factor, due_slack_factor=due_slack_factor,
                              production_factor=production_factor, spatial_factor=spatial_factor)
    return prepare_instance(raw)


def scenario_from_base(base, *, warehouse_ratio=None, fleet_factor=1.0,
                       production_factor=1.0, spatial_factor=1.0):
    if any(not 0 < value < float("inf") for value in (fleet_factor,production_factor,spatial_factor)):
        raise ValueError("Scenario factors must be finite and positive")
    result = deepcopy(base)
    if warehouse_ratio is not None:
        if not 0 < warehouse_ratio < float("inf"):
            raise ValueError("warehouse_ratio must be finite and positive")
        result["warehouse_capacity"] = max(1,math.ceil(warehouse_ratio*sum(sum(o["quantities"].values()) for o in result["orders"])))
    vehicles = base["vehicles"]
    result["vehicles"] = [dict(deepcopy(vehicles[i%len(vehicles)]),id=f"V{i+1:02d}")
                          for i in range(max(1,math.ceil(len(vehicles)*fleet_factor)))]
    for workshop in result["workshops"]:
        for stage in workshop["stages"]:
            for machine in stage:
                machine["fixed_time"] *= production_factor
                machine["unit_time"] *= production_factor
    if spatial_factor != 1.0:
        depot = result["depot"]
        for order in result["orders"]:
            order["location"] = [round(depot[j]+spatial_factor*(v-depot[j]),8) for j,v in enumerate(order["location"])]
    result["scenario"] = dict(warehouse_ratio=warehouse_ratio, fleet_factor=fleet_factor,
                              production_factor=production_factor, spatial_factor=spatial_factor)
    return prepare_instance(result)


def processing_bound(workshops, quantities):
    bounds = []
    for shop in workshops:
        q = quantities[shop["product"]]
        if q:
            bounds.append(sum(min(m["fixed_time"] + m["unit_time"] * q
                                  for m in stage if m["capacity"] >= q)
                              for stage in shop["stages"]))
    return max(bounds)


def generate(row, template, rules):
    rng = random.Random(row["instance_seed"])
    n = row["orders"]
    case = {k: deepcopy(template[k]) for k in (
        "time_unit", "distance_unit", "depot", "storage_cost_per_line_hour",
        "workshops", "vehicles", "warehouse_capacity", "time_scale")}
    case.update(name=row["instance_id"], data_origin="Seeded synthetic revision benchmark",
                horizon=3*n, cost_scale=200*n, generation={"version": 2, "seed": row["instance_seed"],
                    "n_orders": n, "replicate": row["replicate"], "split": row["split"]})
    products = [shop["product"] for shop in case["workshops"]]
    max_speed = max(v["speed"] for v in case["vehicles"])
    orders = []
    for _ in range(n):
        while True:
            q = {p: rng.choice(rules["positive_quantity_distribution"])
                 if rng.random() < rules["nonzero_probability"] else 0 for p in products}
            if any(q.values()):
                break
        release = rng.uniform(0, rules["release_window_factor"] * n)
        angle = rng.randrange(4) * math.pi / 2 + rng.uniform(-0.2, 0.2)
        radius = rng.uniform(8, 24)
        location = [case["depot"][0] + radius*math.cos(angle),
                    case["depot"][1] + radius*math.sin(angle)]
        due = (release + processing_bound(case["workshops"], q)
               + math.dist(case["depot"], location) / max_speed
               + rng.uniform(*rules["due_slack_hours"]))
        orders.append(dict(quantities=q, release=release, due=due, location=location,
                           penalty_per_unit_hour=rng.choice(rules["tardiness_rate_values"])))

    orders.sort(key=lambda order: order["release"])
    case["orders"] = [dict(id=f"O{i:03d}", **o) for i, o in enumerate(orders, 1)]
    return case
