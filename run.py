import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from alc_llm.assembly_workflow import build_bundle, load_service_bundle
from alc_llm.backend.operations import prepare_instance
from alc_llm.compact import CompactProposer
from alc_llm.config import StudyConfig
from alc_llm.coordinator import run
from alc_llm.instances import generate, generate_case
from alc_llm.llm import LLMProposer
from alc_llm.provider_transport import RuntimeClient
from alc_llm.serialization import load, serial

ART = ROOT / "artifacts"
CFG = ROOT / "configs"
METHODS = ("llm_alc", "fixed_alc", "adaptive_alc", "rule_alc", "random_action_alc")
ACTIONS = {"Kit": "kit_sync", "Batch": "batch_merge", "Dispatch": "urgent_split",
           "Route": "route_merge", "RhoUp": "rho_up", "RhoDown": "rho_down"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def live_client(group):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("Set DEEPSEEK_API_KEY for live calls.")
    v = load(CFG / "decoding.json")[group]
    return RuntimeClient(key, model=v["model"], max_calls=6 if group == "assembly" else 10000,
                         timeout=150, thinking=v["thinking"]["type"] == "enabled",
                         reasoning_effort=v["reasoning_effort"], max_tokens=v["max_tokens"])


def check_files():
    demo = load(ART / "instance.json")
    load_service_bundle(ART, demo)
    if serial(generate_case(20261017, 20)) != demo:
        raise ValueError("Demo data mismatch")
    g = load(CFG / "generation.json")
    seen = set()
    for row in rows(CFG / "seeds.csv"):
        n, case = int(row["orders"]), row["case"]
        if (n, case) in seen:
            continue
        seen.add((n, case))
        obj = load(ROOT / "data" / f"n{n}" / f"{case}.json")
        seed = int(row["data_seed"])
        spec = dict(orders=n, instance_seed=seed, instance_id=obj["name"],
                    replicate=seed % 1000, split="main")
        raw = generate(spec, g["resources"], g["rules"])
        if serial(prepare_instance(raw)) != obj:
            raise ValueError((n, case))
    print("Instances", len(seen) + 1)
    for group in ("demo", "main", "ablation"):
        unique = set()
        for r in rows(ROOT / "results" / (group + ".csv")):
            key = tuple(r[k] for k in ("orders", "case", "seed", "omit", "round"))
            if key in unique or r["action"] not in ACTIONS or r["action"] == r["omit"]:
                raise ValueError(key)
            if r["adopt"] not in ("0", "1") or (group == "ablation") != bool(r["omit"]):
                raise ValueError(key)
            unique.add(key)
        print(group, len(unique))


class Replay:
    strict = True

    def __init__(self, group, n, case, seed, omit):
        self.proposals = {int(r["round"]): r for r in rows(ROOT / "results" / (group + ".csv"))
                          if (int(r["orders"]), r["case"], int(r["seed"]), r["omit"]) == (n, case, seed, omit)}
        if not self.proposals:
            raise ValueError("No matching trace")
        self.checked = set()

    def __call__(self, context):
        r = self.proposals.get(context["round"])
        if r is None:
            return dict(action="keep", focus_orders=[], intensity=1.0)
        action = ACTIONS[r["action"]]
        if action not in context["allowed_actions"]:
            raise ValueError(("Ineligible action", context["round"]))
        focus = [f"O{int(r[k]):03d}" for k in ("o1", "o2", "o3", "o4", "o5", "o6") if r[k]]
        return dict(action=action, focus_orders=focus, intensity=float(r["intensity"]))

    def check(self, event):
        k = event["round"]
        row = self.proposals.get(k)
        if row is None:
            return
        g, m = event["gate"], event["metrics"]
        values = {"ref_cost": g["paired_reference"]["physical_cost"], "try_cost": g["proposal_trial"]["physical_cost"],
                  "ref_gap": g["paired_reference"]["gap"], "try_gap": g["proposal_trial"]["gap"],
                  "sel_cost": m["physical_cost"], "sel_gap": m["coupling_max_hours"], "rho": m["rho"],
                  "adopt": int(g["selected_source"] == "semantic"), "sel_ok": int(m["physical_feasible"]),
                  "try_ok": int(g["proposal_trial"]["physical_feasible"]),
                  "ref_ok": int(g["paired_reference"]["physical_feasible"])}
        for name, got in values.items():
            if not math.isclose(float(row[name]), got, rel_tol=1e-7, abs_tol=1e-6):
                raise ValueError(("Replay mismatch", k, name, float(row[name]), got))
        self.checked.add(k)


def schedule(args):
    group = "demo" if args.demo else "ablation" if args.omit else "main"
    n, case, seed = (20, "D", 21) if args.demo else (args.orders, args.case, args.seed)
    if args.omit and (args.demo or n != 20 or args.method != "llm_alc"):
        raise SystemExit("Ablations require a 20-order main instance and llm_alc.")
    if args.demo and args.method != "llm_alc":
        raise SystemExit("Use llm_alc for the demo.")
    if args.live and args.method != "llm_alc":
        raise SystemExit("Live inference requires llm_alc.")
    settings = load(CFG / "solver.json")["demo" if args.demo else f"n{n}"]
    limit = settings.pop("last_llm_round")
    instance = load(ART / "instance.json" if args.demo else ROOT / "data" / f"n{n}" / f"{case}.json")
    control = None
    if not args.demo:
        match = next(r for r in rows(CFG / "seeds.csv")
                     if (int(r["orders"]), r["case"], int(r["seed"])) == (n, case, seed))
        control = int(match[args.method])
    adviser = callback = None
    if args.method == "llm_alc":
        if args.live:
            client = live_client(group)
            adviser = LLMProposer(client) if args.demo else CompactProposer(client, n, ACTIONS.get(args.omit))
            adviser.strict = True
        else:
            adviser = Replay(group, n, case, seed, args.omit)
            callback = adviser.check
    config = StudyConfig(**settings, controller=args.method, solver_seed=seed, controller_seed=control,
                         policy_fingerprint=getattr(adviser, "fingerprint", "offline"))
    result = run(instance, config, proposer=adviser, service_bundle=ART if args.demo else None,
                 last_llm_round=limit, round_callback=callback)
    if result["status"] != "converged" or not result["final"]["feasible"]:
        raise RuntimeError(result["status"])
    if isinstance(adviser, Replay) and adviser.checked != adviser.proposals.keys():
        raise ValueError("Incomplete replay")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", type=int, choices=range(10, 51, 5), default=20)
    parser.add_argument("--case", choices=["I1", "I2", "I3"], default="I1")
    parser.add_argument("--seed", type=int, choices=range(31001, 31006), default=31001)
    parser.add_argument("--omit", choices=tuple(ACTIONS), default="")
    parser.add_argument("--method", choices=METHODS, default="llm_alc")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--build", metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    if args.check:
        check_files()
        return
    if args.build:
        if not args.live:
            parser.error("Add --live to request a new online build.")
        target = Path(args.build).resolve()
        if target.exists():
            parser.error("Choose a new directory.")
        build_bundle(load(ART / "instance.json"), (ART / "business_requirements.txt").read_text(encoding="utf-8"),
                     target, live_client("assembly"))
        return
    z = schedule(args)
    print(json.dumps(dict(cost=round(z["final"]["cost"], 6), rounds=z["rounds"])))


if __name__ == "__main__":
    main()
