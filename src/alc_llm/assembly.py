from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import math
from pathlib import Path
import re
from typing import Any

from .backend.services import DeliveryService, ProductionService
from .serialization import digest, save


ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = ROOT / "prompts"
CONSTRAINTS = [
    "product_line_coverage", "batch_capacity", "machine_eligibility",
    "processing_duration", "machine_nonoverlap", "nonnegative_time",
    "stage_precedence", "release_time", "production_horizon", "order_integrity",
    "delivery_order_coverage", "loading_readiness", "vehicle_capacity", "vehicle_reuse",
    "travel_time_consistency", "delivery_departure_horizon", "warehouse_capacity",
]
SUPPORTED_MODEL = {
    "schema": "batch_pd_v1",
    "time_unit": "hour",
    "distance_unit": "km",
    "coupling_variables": ["product_completion", "order_pickup"],
    "storage_basis": "line_hour",
    "inventory_interval": "product_completion_to_order_pickup",
    "warehouse_capacity_basis": "product_quantity",
    "due_date_policy": "soft_tardiness",
    "planning_horizon_policy": "production_completion_and_delivery_departure_only",
    "order_line_policy": "indivisible_by_product",
    "constraints": CONSTRAINTS,
}
REGISTRY = {
    "production": {
        "algorithm": "GA", "component": "alc_llm.backend.services.ProductionService",
        "strategies": ["balanced", "reduce_batches", "advance_completion", "synchronize_kitting"],
    },
    "delivery": {
        "algorithm": "ALNS", "component": "alc_llm.backend.services.DeliveryService",
        "strategies": ["balanced", "route_regroup", "reduce_routes", "advance_pickup"],
    },
}
_NON_ENGLISH_SCRIPT = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_HARD_FIELDS = {"hard_deadline", "hard_due_date", "latest_arrival", "hard_due_dates",
                "strict_deadlines", "time_windows", "delivery_deadline"}


class AssemblyError(ValueError):

    def __init__(self, code: str, issues: list[str]):
        self.code = code
        self.issues = issues
        super().__init__(f"{code}: {'; '.join(issues)}")


def _reject(code: str, *issues: str) -> None:
    raise AssemblyError(code, list(issues))


def _english(value: Any, path: str) -> None:

    if isinstance(value, str) and _NON_ENGLISH_SCRIPT.search(value):
        _reject("non_english_record", f"{path} contains non-English script.")
    if isinstance(value, dict):
        for key, item in value.items():
            _english(key, path + ".key")
            _english(item, f"{path}.{key}")
    if isinstance(value, list):
        for i, item in enumerate(value):
            _english(item, f"{path}[{i}]")


def _keys(value: Any, required: set[str], optional: set[str], path: str) -> None:
    if not isinstance(value, dict):
        _reject("invalid_schema", f"{path} must be an object.")
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing:
        _reject("missing_information", f"{path} is missing {', '.join(sorted(missing))}.")
    if extra:
        _reject("unsupported_fields", f"{path} has unsupported fields: {', '.join(sorted(extra))}.")


def _number(value: Any, path: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _reject("invalid_business_data", f"{path} must be a finite number.")
    if value < 0 or (positive and value == 0):
        _reject("invalid_business_data", f"{path} must be {'positive' if positive else 'nonnegative'}.")


def _text(value: Any, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        _reject("missing_information", f"{path} must be a nonempty English string.")


def _location(value: Any, path: str) -> None:
    if not isinstance(value, list) or len(value) != 2:
        _reject("invalid_business_data", f"{path} must contain two coordinates.")
    for coordinate in value:
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)) or not math.isfinite(coordinate):
            _reject("invalid_business_data", f"{path} contains a nonfinite coordinate.")


def _nonempty_list(value: Any, path: str) -> None:
    if not isinstance(value, list) or not value:
        _reject("missing_information", f"{path} must be a nonempty list.")


def _hard_requirement(value: Any, path: str = "business") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in _HARD_FIELDS and item not in (False, None, [], {}):
                _reject("unsupported_requirement", f"{path}.{key}: hard customer deadlines/time windows are unsupported.")
            _hard_requirement(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _hard_requirement(item, f"{path}[{i}]")


def validate_business(business: dict) -> dict:
    _keys(business, {"description", "instance", "requirements"}, set(), "business")
    _english(business, "business")
    _text(business["description"], "business.description")
    _hard_requirement(business)
    _keys(business["requirements"], {"due_date_policy"}, set(), "business.requirements")
    if business["requirements"]["due_date_policy"] != "soft_tardiness":
        _reject("unsupported_requirement", "Only soft_tardiness due dates are supported.")

    text = re.sub(r"\b(?:no|without)\s+hard\s+(?:deadlines?|due dates?)\b", "", business["description"].lower())
    if re.search(r"\bhard\s+(?:deadlines?|due dates?)\b|\bno tardiness (?:is )?allowed\b|\bmust arrive by\b", text):
        _reject("unsupported_requirement", "The business text requests a hard customer deadline.")
    instance = business["instance"]
    required = {"time_unit", "distance_unit", "horizon", "depot", "warehouse_capacity",
                "storage_cost_per_line_hour", "time_scale", "cost_scale", "orders", "workshops", "vehicles"}
    _keys(instance, required, {"name", "data_origin"}, "instance")
    if instance["time_unit"] != "hour" or instance["distance_unit"] != "km":
        _reject("unsupported_units", "The supported instance uses hours and kilometres.")
    for key in ("horizon", "warehouse_capacity", "time_scale", "cost_scale"):
        _number(instance[key], f"instance.{key}", positive=True)
    _number(instance["storage_cost_per_line_hour"], "instance.storage_cost_per_line_hour")
    _location(instance["depot"], "instance.depot")
    for key in ("orders", "workshops", "vehicles"):
        _nonempty_list(instance[key], f"instance.{key}")
    products, machine_ids = set(), set()
    for si, shop in enumerate(instance["workshops"]):
        path = f"instance.workshops[{si}]"
        _keys(shop, {"product", "stages"}, set(), path)
        _text(shop["product"], path + ".product")
        if shop["product"] in products:
            _reject("invalid_business_data", "Each product must have one supported workshop definition.")
        products.add(shop["product"])
        _nonempty_list(shop["stages"], path + ".stages")
        for ti, stage in enumerate(shop["stages"]):
            _nonempty_list(stage, f"{path}.stages[{ti}]")
            for machine in stage:
                _keys(machine, {"id", "capacity", "fixed_time", "unit_time", "hour_cost", "setup_cost"}, set(), path + ".machine")
                _text(machine["id"], path + ".machine.id")
                if machine["id"] in machine_ids:
                    _reject("unsupported_requirement", "Shared physical machines across stages/workshops require an extended kernel.")
                machine_ids.add(machine["id"])
                for key in ("capacity", "fixed_time", "unit_time", "hour_cost", "setup_cost"):
                    _number(machine[key], path + ".machine." + key, positive=key == "capacity")
                if machine["fixed_time"] == machine["unit_time"] == 0:
                    _reject("invalid_business_data", "Each machine needs a positive processing-time term.")
    order_ids = set()
    for oi, order in enumerate(instance["orders"]):
        path = f"instance.orders[{oi}]"
        _keys(order, {"id", "release", "due", "penalty_per_unit_hour", "location", "quantities"}, set(), path)
        _text(order["id"], path + ".id")
        if order["id"] in order_ids:
            _reject("invalid_business_data", "Order IDs must be unique.")
        order_ids.add(order["id"])
        for key in ("release", "due", "penalty_per_unit_hour"):
            _number(order[key], path + "." + key)
        if order["release"] > instance["horizon"]:
            _reject("invalid_business_data", "An order release lies after the production horizon.")
        _location(order["location"], path + ".location")
        if not isinstance(order["quantities"], dict) or not order["quantities"]:
            _reject("missing_information", path + ".quantities is missing.")
        if not set(order["quantities"]).issubset(products):
            _reject("unsupported_requirement", "An order references a product with no workshop definition.")
        for key, value in order["quantities"].items():
            _number(value, path + ".quantities." + key)
        if sum(order["quantities"].values()) <= 0:
            _reject("invalid_business_data", "Every order must contain at least one positive product quantity.")
    vehicle_ids = set()
    for vi, vehicle in enumerate(instance["vehicles"]):
        path = f"instance.vehicles[{vi}]"
        _keys(vehicle, {"id", "capacity", "speed", "rental_per_trip", "cost_per_distance"}, set(), path)
        _text(vehicle["id"], path + ".id")
        if vehicle["id"] in vehicle_ids:
            _reject("invalid_business_data", "Vehicle IDs must be unique.")
        vehicle_ids.add(vehicle["id"])
        for key in ("capacity", "speed", "rental_per_trip", "cost_per_distance"):
            _number(vehicle[key], path + "." + key, positive=key in ("capacity", "speed"))
    return deepcopy(instance)


def _model(payload: Any) -> None:
    _keys(payload, {"status", "supported_model", "interpretation", "missing_fields", "unsupported_requirements"}, set(), "model_response")
    for key in ("missing_fields", "unsupported_requirements"):
        if not isinstance(payload[key], list) or any(not isinstance(x, str) for x in payload[key]):
            _reject("invalid_model_response", f"{key} must be a list of English strings.")
    if payload["status"] != "ready" or payload["missing_fields"] or payload["unsupported_requirements"]:
        _reject("model_not_ready", *(payload["missing_fields"] + payload["unsupported_requirements"] or ["The modelling agent did not approve the supported requirements."]))
    if payload["supported_model"] != SUPPORTED_MODEL:
        _reject("model_semantics_changed", "The proposed model differs from the supported constraint and unit contract.")
    _text(payload["interpretation"], "model_response.interpretation")


def _spec(payload: Any, role: str) -> None:
    _keys(payload, {"role", "algorithm", "strategy", "component", "code_generation_mode"}, set(), "code_response")
    registry = REGISTRY[role]
    if (payload["role"] != role or payload["algorithm"] != registry["algorithm"]
            or payload["component"] != registry["component"]
            or payload["strategy"] not in registry["strategies"]
            or payload["code_generation_mode"] != "trusted_adapter"):
        _reject("incompatible_component", "Algorithm, component, strategy and subsystem role must match the supplied registry.")


def compile_adapter(role: str, spec: dict) -> str:
    if role not in REGISTRY:
        _reject("unsupported_role", "Role must be production or delivery.")
    _spec(spec, role)
    cls = "ProductionService" if role == "production" else "DeliveryService"
    return (
        f"from alc_llm.backend.services import {cls}\n"
        "from alc_llm.backend.operations import prepare_instance\n\n"
        f"SPEC = {spec!r}\n"
        "PROVENANCE = 'trusted_template_with_LLM_selected_component_configuration'\n\n"
        "def make_service(instance):\n"
        f"    return {cls}(prepare_instance(instance))\n\n"
        "def default_advice():\n"
        "    return {'strategy': SPEC['strategy']}\n\n"
        "def solve_local(instance, *, state=None, warm_start=None, advice=None,\n"
        "                budget=160, seed=1, **kwargs):\n"
        "    service = make_service(instance)\n"
        "    search_advice = default_advice()\n"
        "    search_advice.update(advice or {})\n"
        "    return service.solve(state=state, warm_start=warm_start,\n"
        "                         advice=search_advice, budget=budget, seed=seed,\n"
        "                         **kwargs)\n"
    )


def _kernel_hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent / "backend"
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in ("operations.py", "services.py", "bootstrap.py")}


def build(business: dict, role: str, output_dir: str | Path, client: Any) -> dict:
    if role not in REGISTRY:
        _reject("unsupported_role", "Role must be production or delivery.")
    out = Path(output_dir)
    if out.exists():
        _reject("immutable_output_exists", "Use a new output directory for each assembly attempt.")
    out.mkdir(parents=True)
    manifest = {
        "schema": "solver_assembly_v1", "role": role, "status": "building",
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "completed_roles": [],
        "provenance": {
            "model_interpretation": "LLM proposal checked against a supported model contract",
            "algorithm_configuration": "LLM selection from a finite component registry",
            "adapter_source": "deterministic trusted template",
            "solver_kernel": "existing reviewed GA/ALNS implementation",
            "llm_generated_solver_kernel": False,
        },
        "schedule_validation": {"status": "not_run", "reason": "Assembly checks do not certify schedule feasibility or objective correctness."},
        "kernel_sha256": _kernel_hashes(),
    }
    save(out / "manifest.json", manifest)
    exchanges = []
    stage = "input_validation"

    def call(agent: str, context: dict) -> dict:
        prompt_path = PROMPT_DIR / f"{agent}.txt"
        system = prompt_path.read_text(encoding="utf-8").strip()
        _english(system, agent + ".system")
        record = {"agent": agent, "system_prompt": system, "context": deepcopy(context),
                  "prompt_sha256": hashlib.sha256(system.encode()).hexdigest()}
        try:
            result = client.call(system, deepcopy(context))
        except Exception as exc:
            record["response"] = {"payload": None, "metadata": {"status": "client_exception", "error_type": type(exc).__name__}}
            exchanges.append(record)
            save(out / "exchanges.json", exchanges)
            _reject("client_exception", f"{agent} failed with {type(exc).__name__}.")
        if not isinstance(result, dict) or "payload" not in result or not isinstance(result.get("metadata"), dict):
            record["response"] = {"payload": None, "metadata": {"status": "invalid_client_contract"}}
            exchanges.append(record)
            save(out / "exchanges.json", exchanges)
            _reject("invalid_client_contract", "The client must return payload and metadata objects.")
        record["response"] = {"payload": result["payload"], "metadata": result["metadata"]}
        exchanges.append(record)
        save(out / "exchanges.json", exchanges)
        if result["metadata"].get("status") != "ok":
            _reject("agent_call_failed", f"{agent} returned status {result['metadata'].get('status', 'missing')}.")
        _english(result["payload"], agent + ".payload")
        return deepcopy(result["payload"])

    try:
        manifest["business_sha256"] = digest(business)
        save(out / "business.json", business)
        instance = validate_business(business)
        stage = "model_agent"
        model = call(stage, {
            "role": role, "business": business, "supported_model": SUPPORTED_MODEL,
            "response_schema": {"status": "ready | needs_information | unsupported", "supported_model": SUPPORTED_MODEL,
                                "interpretation": "English explanation", "missing_fields": [], "unsupported_requirements": []},
        })
        _model(model)
        save(out / "model.json", model)
        manifest["completed_roles"].append(stage)
        stage = "code_agent"
        spec = call(stage, {
            "role": role, "approved_model": model, "component_registry": REGISTRY[role],
            "response_schema": {"role": role, "algorithm": REGISTRY[role]["algorithm"], "strategy": "one supplied strategy",
                                "component": REGISTRY[role]["component"], "code_generation_mode": "trusted_adapter"},
        })
        _spec(spec, role)
        save(out / "spec.json", spec)
        manifest["completed_roles"].append(stage)
        source = compile_adapter(role, spec)
        adapter = out / f"{role}_adapter.py"
        adapter.write_text(source, encoding="utf-8", newline="\n")
        compile(source, str(adapter), "exec")
        module_spec = importlib.util.spec_from_file_location("_compiled_assembly_adapter", adapter)
        if module_spec is None or module_spec.loader is None:
            _reject("adapter_import_failed", "The compiled adapter could not be loaded.")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        service = module.make_service(instance)
        expected_class = ProductionService if role == "production" else DeliveryService
        if type(service) is not expected_class or module.default_advice() != {"strategy": spec["strategy"]}:
            _reject("adapter_construction_failed", "The adapter did not construct the specified reviewed kernel.")
        checks = {"business_schema": "passed", "supported_model": "passed", "role_algorithm_compatibility": "passed",
                  "adapter_syntax": "passed", "adapter_import": "passed", "kernel_construction": "passed",
                  "schedule_constraints": "not_run", "objective_recomputation": "not_run"}
        stage = "validation_agent"
        review = call(stage, {
            "role": role, "business": business, "approved_model": model, "assembly_spec": spec,
            "adapter_source": source, "deterministic_checks": checks,
            "response_schema": {"approved": True, "issues": [], "summary": "English review of model and assembly only"},
        })
        _keys(review, {"approved", "issues", "summary"}, set(), "validation_response")
        if not isinstance(review["issues"], list) or any(not isinstance(x, str) for x in review["issues"]):
            _reject("invalid_review", "Review issues must be English strings.")
        if review["approved"] is not True or review["issues"]:
            _reject("review_rejected", *(review["issues"] or ["The validation agent did not approve the assembly."]))
        _text(review["summary"], "validation_response.summary")
        save(out / "review.json", review)
        manifest["completed_roles"].append(stage)
        manifest.update(status="compiled_not_schedule_validated", deterministic_checks=checks,
                        adapter_file=adapter.name, adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                        model_sha256=digest(model), spec_sha256=digest(spec), exchanges_sha256=digest(exchanges))
        manifest["build_id"] = digest({key: manifest[key] for key in ("business_sha256", "role", "kernel_sha256", "adapter_sha256", "model_sha256", "spec_sha256")})
        save(out / "manifest.json", manifest)
        return deepcopy(manifest)
    except AssemblyError as exc:
        manifest.update(status="blocked", failed_stage=stage, failure_code=exc.code, issues=exc.issues)
        save(out / "manifest.json", manifest)
        raise
    except Exception as exc:

        manifest.update(status="blocked", failed_stage=stage, failure_code="assembly_exception", issues=[type(exc).__name__])
        save(out / "manifest.json", manifest)
        raise AssemblyError("assembly_exception", [type(exc).__name__]) from exc
