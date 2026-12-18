from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
from typing import Any

from .assembly import AssemblyError, build, compile_adapter, _kernel_hashes, validate_business
from .backend.audit import audit
from .backend.operations import commit, prepare_instance
from .serialization import digest, load, save


DERIVED_FIELDS = {"lines", "line_index", "generation", "scenario"}


def business_instance(instance: dict) -> dict:
    return {key: deepcopy(value) for key, value in instance.items() if key not in DERIVED_FIELDS}


def _import_adapter(path: Path, expected_source: str):
    if path.read_text(encoding="utf-8") != expected_source:
        raise AssemblyError("adapter_source_changed", ["Adapter does not match the approved compiler output."])
    spec = importlib.util.spec_from_file_location("_released_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise AssemblyError("adapter_import_failed", ["The released adapter cannot be imported."])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ConfiguredService:

    def __init__(self, service: Any, default_advice: dict, provenance: dict):
        self._service = service
        self.default_advice = deepcopy(default_advice)
        self.provenance = deepcopy(provenance)

    def __getattr__(self, key):
        return getattr(self._service, key)

    def solve(self, state=None, warm_start=None, advice=None, budget=160, seed=1, **kwargs):
        effective_advice = deepcopy(self.default_advice)
        effective_advice.update(advice or {})
        result = self._service.solve(state=state, warm_start=warm_start,
                                     advice=effective_advice, budget=budget, seed=seed, **kwargs)
        result["service_report"]["assembled_service"] = deepcopy(self.provenance)
        result["service_report"]["effective_advice"] = effective_advice
        return result


class ServiceBundle:

    def __init__(self, directory: Path, manifest: dict):
        self.directory = directory
        self.manifest = deepcopy(manifest)
        self.fingerprint = manifest["bundle_fingerprint"]

    def make_services(self, instance: dict):
        if digest(business_instance(instance)) != self.manifest["instance_sha256"]:
            raise AssemblyError("instance_mismatch", ["The service bundle was released for different business data."])
        if _kernel_hashes() != self.manifest["kernel_sha256"]:
            raise AssemblyError("kernel_changed", ["Reviewed numerical kernels changed after service release."])
        services = []
        for role in ("production", "delivery"):
            entry = self.manifest["services"][role]
            spec = load(self.directory / role / "spec.json")
            if digest(spec) != entry["spec_sha256"]:
                raise AssemblyError("configuration_changed", ["An approved component configuration changed."])
            module = _import_adapter(self.directory / role / entry["adapter_file"], compile_adapter(role, spec))
            provenance = {"bundle_fingerprint": self.fingerprint, "role": role,
                          "build_id": entry["build_id"], "adapter_sha256": entry["adapter_sha256"],
                          "algorithm": spec["algorithm"], "strategy": spec["strategy"]}
            services.append(ConfiguredService(module.make_service(instance), module.default_advice(), provenance))
        return tuple(services)


def _fingerprint(manifest: dict) -> str:
    return digest({key: manifest[key] for key in ("schema", "business_sha256", "instance_sha256",
                   "kernel_sha256", "services")})


def load_service_bundle(directory: str | Path, instance: dict) -> ServiceBundle:
    directory = Path(directory).resolve()
    manifest = load(directory / "service_bundle.json")
    if manifest.get("status") != "released" or manifest.get("bundle_fingerprint") != _fingerprint(manifest):
        raise AssemblyError("bundle_not_released", ["A released, unchanged service bundle is required."])
    validation = load(directory / "schedule_validation.json")
    if not validation.get("passed") or digest(validation) != manifest["schedule_validation_sha256"]:
        raise AssemblyError("validation_changed", ["The executable schedule validation is missing or changed."])
    bundle = ServiceBundle(directory, manifest)
    bundle.make_services(instance)
    return bundle


def build_bundle(instance: dict, description: str, output_dir: str | Path, client: Any,
                 *, local_evaluations: int = 160, solver_seed: int = 21) -> dict:
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise AssemblyError("immutable_output_exists", ["Use a new directory for each service-bundle build."])
    if isinstance(local_evaluations, bool) or not isinstance(local_evaluations, int) or local_evaluations < 1:
        raise ValueError("local_evaluations must be a positive integer")
    out.mkdir(parents=True, exist_ok=True)
    business = {"description": description.strip(), "instance": business_instance(instance),
                "requirements": {"due_date_policy": "soft_tardiness"}}
    manifest = {"schema": "local_service_bundle_v1", "status": "building",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "business_sha256": digest(business), "instance_sha256": digest(business["instance"]),
                "kernel_sha256": _kernel_hashes(), "services": {},
                "construction": "LLM interpretation and component selection; compiled Python adapters; existing GA/ALNS kernels",
                "llm_generated_solver_kernel": False}
    save(out / "service_bundle.json", manifest)
    save(out / "business_input.json", business)
    save(out / "instance.json", instance)
    (out / "business_requirements.txt").write_text(description.strip() + "\n", encoding="utf-8")
    try:
        raw = validate_business(business)
        for role in ("production", "delivery"):
            result = build(business, role, out / role, client)
            manifest["services"][role] = {key: result[key] for key in
                    ("build_id", "adapter_file", "adapter_sha256", "model_sha256", "spec_sha256")}
            save(out / "service_bundle.json", manifest)
        manifest["bundle_fingerprint"] = _fingerprint(manifest)
        provisional = ServiceBundle(out, manifest)
        prepared = prepare_instance(raw)
        production, delivery = provisional.make_services(prepared)
        p = production.solve(budget=local_evaluations, seed=solver_seed)
        d = delivery.solve(actual_inbound=p["inbound"], budget=local_evaluations, seed=solver_seed)
        evaluations = production.last_evaluations + delivery.last_evaluations
        actual = commit(prepared, p, d)
        repair_used = False
        if not actual["feasible"]:
            d = delivery.repair_singleton(p["inbound"])
            evaluations += delivery.last_evaluations
            actual = commit(prepared, p, d)
            repair_used = True
        joint_bootstrap_used=False
        if not actual['feasible']:
            from .backend.bootstrap import serial_order_bootstrap
            p,d=serial_order_bootstrap(prepared)
            evaluations+=2
            actual=commit(prepared,p,d)
            joint_bootstrap_used=True
        validation = audit(prepared, actual)
        validation.update(validation_stage="pre_release_execution", solver_seed=solver_seed,
                          local_evaluation_budget_per_service=local_evaluations,
                          actual_local_evaluations=evaluations, singleton_repair_used=repair_used,
                          warehouse_aware_joint_bootstrap_used=joint_bootstrap_used,
                          production_service=production.provenance, delivery_service=delivery.provenance)
        save(out / "schedule_validation.json", validation)
        save(out / "local_execution.json", {"production": p, "delivery": d, "physical_schedule": actual})
        if not validation["passed"]:
            raise AssemblyError("schedule_validation_failed", validation["issues"])
        manifest.update(status="released", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        schedule_validation_sha256=digest(validation),
                        pre_release_evaluations=evaluations, initial_physical_cost=actual["cost"])
        save(out / "service_bundle.json", manifest)
        return deepcopy(manifest)
    except Exception as exc:
        manifest.update(status="blocked", failure_code=exc.code if isinstance(exc, AssemblyError) else type(exc).__name__,
                        issues=exc.issues if isinstance(exc, AssemblyError) else [type(exc).__name__])
        save(out / "service_bundle.json", manifest)
        raise
