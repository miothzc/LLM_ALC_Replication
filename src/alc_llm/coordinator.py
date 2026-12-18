from copy import deepcopy
from pathlib import Path
import time
import numpy as np

from .actions import ACTIONS, CATALOG, penalty, signature, transform, validate
from .backend.operations import commit, order_ready, prepare_instance
from .backend.projection import project
from .backend.services import Coordination, ProductionService, DeliveryService
from .backend.timing import TimingProblem
from .backend.audit import audit
from .config import StudyConfig
from .controllers import merge_opportunities, random_proposal, rule_proposal
from .serialization import digest, load, serial

SCHEMA_VERSION = "paper-study-1"


def numerical_source_fingerprint():
    import hashlib
    package = Path(__file__).parent
    sources = [package/name for name in ("coordinator.py","controllers.py","config.py","actions.py","instances.py","serialization.py",
                                         "assembly.py","assembly_workflow.py")]
    sources += sorted((package/"backend").glob("*.py"))
    return digest({str(path.relative_to(package)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})


class InitializationFailure(RuntimeError):
    def __init__(self, reason, evaluations, validation=None):
        super().__init__(reason)
        self.evaluations, self.validation = evaluations, validation


def physical_response(instance, actual):
    if "production" in actual:
        return np.r_[actual["production"]["inbound"], actual["delivery"]["pickup"]]
    return np.r_[actual["inbound"], actual["pickup"]]


def _local_services(instance, service_factory=None):
    return service_factory(instance) if service_factory is not None else (ProductionService(instance), DeliveryService(instance))


def initialize(instance, config, service_factory=None):
    production, delivery = _local_services(instance, service_factory)
    initial_delivery_evaluations, repair_started, joint_evaluations = 0, False, 0
    try:
        p = production.solve(budget=config.local_evaluations, seed=config.solver_seed)
        d = delivery.solve(actual_inbound=p["inbound"], budget=config.local_evaluations, seed=config.solver_seed)
        initial_delivery_evaluations = delivery.last_evaluations
        actual = commit(instance, p, d)
        if not actual["feasible"]:
            repair_started = True
            d = delivery.repair_singleton(p["inbound"])
            actual = commit(instance, p, d)
        if not actual['feasible']:
            from .backend.bootstrap import serial_order_bootstrap
            joint_evaluations=2
            p,d=serial_order_bootstrap(instance)
            actual=commit(instance,p,d)
    except (ValueError,RuntimeError) as exc:
        evaluated = production.last_evaluations+delivery.last_evaluations+(initial_delivery_evaluations if repair_started else 0)+joint_evaluations
        raise InitializationFailure(str(exc), evaluated) from exc
    evaluations = production.last_evaluations + delivery.last_evaluations + (initial_delivery_evaluations if repair_started else 0)+joint_evaluations
    validation = audit(instance, actual)
    if not validation["passed"]:
        raise InitializationFailure("Initialization did not find an independently validated feasible schedule: " + ",".join(validation["issues"]), evaluations, validation)
    z = project(instance, np.asarray(d["response"]) / instance["time_scale"])
    zeros = np.zeros(len(z))
    return dict(p=p, d=d, z=z, up=zeros.copy(), ud=zeros.copy(), rho=config.initial_rho, actual=actual), evaluations


def business_report(instance, state):
    actual = state["actual"]
    if "production" in actual:
        p, d = actual["production"], actual["delivery"]
    else:
        p = {"inbound": actual["inbound"], "base_cost": actual["production_base_cost"]}
        d = {key: actual[key] for key in ("arrivals", "pickup", "trips")}
    ready, rows = order_ready(instance, p["inbound"]), []
    for i, order in enumerate(instance["orders"]):
        js = [j for j, line in enumerate(instance["lines"]) if line["order"] == i]
        trip = next(t for t in d["trips"] if i in t["orders"])
        kit = max(ready[o] for o in trip["orders"])
        late = max(0., d["arrivals"][i] - order["due"])
        rows.append(dict(order_id=order["id"], due=order["due"], location=order["location"],
                         quantity=sum(order["quantities"].values()), ready=float(ready[i]), pickup=d["pickup"][i],
                         own_kit_wait=float(sum(max(0., ready[i]-p["inbound"][j]) for j in js)),
                         other_kit_wait=float(max(0., kit-ready[i])),
                         vehicle_wait=float(max(0., d["pickup"][i]-kit)), lateness_hours=late,
                         tardiness_cost=float(late * order["penalty_per_unit_hour"] * sum(order["quantities"].values()))))
    features = {key: float(sum(row[key] for row in rows)) for key in
                ("own_kit_wait", "other_kit_wait", "vehicle_wait", "tardiness_cost")}
    gap = np.asarray(state["p"]["response"]) - state["d"]["response"]
    features.update(warehouse_ratio=float(actual["warehouse"]["peak"]/instance["warehouse_capacity"]),
                    trip_count=len(d["trips"]), base_production_cost=p["base_cost"], physical_cost=actual["cost"],
                    coupling_rms_hours=float(np.sqrt(np.mean(gap**2))), coupling_max_hours=float(np.max(np.abs(gap))))

    units = {"own_kit_wait": "product-line-hours", "other_kit_wait": "order-hours", "vehicle_wait": "order-hours"}
    top = {key: sorted(rows, key=lambda row: row[key], reverse=True)[:6]
           for key in ("own_kit_wait", "other_kit_wait", "vehicle_wait", "tardiness_cost")}
    features["mean_own_kit_wait_hours"] = features["own_kit_wait"] / len(instance["lines"])
    features["mean_other_kit_wait_hours"] = features["other_kit_wait"] / len(rows)
    return dict(features=features, metric_units=units, top_orders=top, all_orders=rows,
                merge_opportunities=merge_opportunities(instance, state, rows))


def _candidate(instance, config, p, d, rho, up, ud, actual, proposal, seed, evaluations, qp_calls):
    diff = np.asarray(p["response"]) - d["response"]
    if not np.all(np.isfinite(diff)) or not np.isfinite(actual["cost"]):
        raise ValueError("Non-finite local response or physical cost")
    check = audit(instance, actual)
    if not check["passed"]:
        actual = deepcopy(actual)
        actual["feasible"] = False
        actual["issues"] = sorted(set(actual.get("issues", []) + check["issues"]))
    overflow = max(0., actual["warehouse"]["peak"]/instance["warehouse_capacity"] - 1.)
    actual_response = physical_response(instance, actual)
    horizon_over = max(0., float(np.max(actual_response))-instance["horizon"])/instance["time_scale"]
    violation = overflow + horizon_over
    if not actual["feasible"] and violation == 0:
        violation = 1.0
    return dict(p=p, d=d, rho=rho, up=up, ud=ud, actual=actual, action=proposal["action"],
                focus=proposal.get("focus_orders", []), seed=seed, evaluations=evaluations,
                local_qp_calls=qp_calls, score=float(actual["cost"]/instance["cost_scale"] + config.score_weight*np.mean((diff/instance["time_scale"])**2)),
                gap=float(np.max(np.abs(diff))), rms=float(np.sqrt(np.mean(diff**2))),
                normalized_violation=violation, audit=check, local_valid=True, error=None)


def failed_candidate(proposal, seed, evaluations, qp_calls, exc):
    return dict(action=proposal["action"], focus=proposal.get("focus_orders", []), seed=seed,
                evaluations=evaluations, local_qp_calls=qp_calls, local_valid=False,
                score=None, gap=None, rms=None, normalized_violation=None,
                actual=dict(feasible=False, cost=None, issues=[type(exc).__name__]),
                error=type(exc).__name__ + ": " + str(exc))


def structural_trial(instance, state, proposal, config, seed, service_factory=None):
    ps, ds = _local_services(instance, service_factory)
    try:
        p, d, rho, up, ud = transform(instance, state, proposal, (config.structural_rho_min, config.structural_rho_max))
        pp = ps.solve(Coordination(np.asarray(state["z"]), up, rho), p, {}, config.local_evaluations, seed)
        dd = ds.solve(Coordination(np.asarray(state["z"]), ud, rho), d,
                      {"focus_orders": proposal.get("focus_orders", [])}, config.local_evaluations, seed)
        actual = commit(instance, pp, dd)
        return _candidate(instance, config, pp, dd, rho, up, ud, actual, proposal, seed,
                          ps.last_evaluations + ds.last_evaluations, 0)
    except (ValueError, RuntimeError) as exc:
        return failed_candidate(proposal, seed, ps.last_evaluations+ds.last_evaluations, 0, exc)


def timing_trial(instance, problem, state, proposal, config):
    local = deepcopy(problem)
    calls = 0
    try:
        rho, up, ud = penalty(state, proposal["action"], (config.timing_rho_min, config.timing_rho_max))
        for side in ("p", "d"):
            if "x" in state[side]:
                getattr(local, side).last = np.asarray(state[side]["x"], float).copy()
        calls += 1
        p = local.p.solve(np.asarray(state["z"]), up, rho, instance["time_scale"])
        calls += 1
        d = local.d.solve(np.asarray(state["z"]), ud, rho, instance["time_scale"])
        actual = local.replay(p, d)
        return _candidate(instance, config, p, d, rho, up, ud, actual, proposal, None, 0, calls)
    except (ValueError, RuntimeError) as exc:
        return failed_candidate(proposal, None, 0, calls, exc)


def rank(candidate):
    return (not candidate["local_valid"], not candidate["actual"]["feasible"],
            candidate["normalized_violation"] if candidate["normalized_violation"] is not None else float("inf"),
            candidate["score"] if candidate["score"] is not None else float("inf"))


def summary(candidate):
    keys = ("action", "focus", "seed", "evaluations", "local_qp_calls", "score", "gap", "rms",
            "normalized_violation", "local_valid", "error")
    return {key: candidate[key] for key in keys} | dict(physical_cost=candidate["actual"]["cost"],
                                                       physical_feasible=candidate["actual"]["feasible"])


def advance(instance, state, candidate):
    if not candidate["local_valid"]:
        raise ValueError("A failed local solve cannot update the ALC state")
    rp = np.asarray(candidate["p"]["response"])/instance["time_scale"]
    rd = np.asarray(candidate["d"]["response"])/instance["time_scale"]
    z = project(instance, (rp+candidate["up"]+rd+candidate["ud"])/2)
    return dict(p=candidate["p"], d=candidate["d"], z=z,
                up=np.asarray(candidate["up"])+rp-z, ud=np.asarray(candidate["ud"])+rd-z,
                rho=candidate["rho"], actual=candidate["actual"])


def convergence_metrics(instance, old_state, state):
    p, d = np.asarray(state["p"]["response"]), np.asarray(state["d"]["response"])
    z = np.asarray(state["z"])*instance["time_scale"]
    actual = physical_response(instance, state["actual"])
    oldz = np.asarray(old_state["z"])*instance["time_scale"]
    pair = float(np.max(np.abs(p-d)))
    consensus = float(max(np.max(np.abs(p-z)), np.max(np.abs(d-z))))
    replay = float(max(np.max(np.abs(p-actual)), np.max(np.abs(d-actual))))
    m, t = len(z), instance["time_scale"]
    return dict(pair_gap_hours=pair, consensus_gap_hours=consensus,
                coupling_max_hours=max(pair, consensus),
                target_movement_hours=float(np.max(np.abs(z-oldz))), replay_change_hours=replay,
                physical_feasible=bool(state["actual"]["feasible"]), physical_cost=state["actual"]["cost"], rho=state["rho"],
                primal_residual_scaled=float(np.linalg.norm(np.r_[p-z, d-z])/t),
                dual_residual_scaled=float(state["rho"]/m*np.sqrt(2)*np.linalg.norm(z-oldz)/t),
                multiplier_norm=float(state["rho"]/m*np.linalg.norm(np.r_[state["up"], state["ud"]])))


def passes(metrics, config):
    values = (metrics["coupling_max_hours"], metrics["target_movement_hours"], metrics["replay_change_hours"])
    return bool(metrics["physical_feasible"] and np.all(np.isfinite(values))
                and values[0] <= config.coupling_tolerance_hours
                and values[1] <= config.target_tolerance_hours
                and values[2] <= config.replay_tolerance_hours)


def adaptive_proposal(events, phase, allowed, config):
    action = "keep"
    if events and events[-1]["phase"] == phase:
        metrics = events[-1]["metrics"]
        r, s = metrics["primal_residual_scaled"], metrics["dual_residual_scaled"]
        if r > config.adaptive_residual_ratio*max(s, 1e-12):
            action = "rho_up"
        elif s > config.adaptive_residual_ratio*max(r, 1e-12):
            action = "rho_down"
    if action not in allowed:
        action = "keep"
    return dict(action=action, focus_orders=[], intensity=1., diagnosis="numerical_residual_balance",
                reason="Compare the previous primal and dual residuals using the declared ratio.",
                prediction={"metric": "coupling_max_hours", "direction": "uncertain"}, evidence=[])


def shared_checkpoint(instance, config, service_bundle=None):
    instance = prepare_instance(instance)
    factory = None
    binding = "built_in_reviewed_components"
    if service_bundle is not None:
        from .assembly_workflow import load_service_bundle
        bundle = load_service_bundle(getattr(service_bundle, "directory", service_bundle), instance)
        binding, factory = bundle.fingerprint, bundle.make_services
    started = time.perf_counter()
    cpu = time.process_time()
    record = dict(instance_sha256=digest(instance), solver_seed=config.solver_seed,
                  local_evaluations=config.local_evaluations, initial_rho=config.initial_rho,
                  service_binding=binding, source_sha256=numerical_source_fingerprint())
    try:
        state, evaluations = initialize(instance, config, factory)
        record.update(state=serial(state), state_sha256=digest(state), evaluations=evaluations)
    except InitializationFailure as exc:
        record.update(error=str(exc), validation=exc.validation, evaluations=exc.evaluations)
    return record | dict(elapsed_seconds=time.perf_counter()-started, cpu_seconds=time.process_time()-cpu)


def run(instance, config, proposer=None, rule_policy=None, *, round_callback=None,
        service_bundle=None, initial_checkpoint=None, last_llm_round=None):
    if isinstance(config, dict):
        config = StudyConfig(**config)
    instance = prepare_instance(instance)
    service_factory = None
    service_binding = dict(schema="coordination_service_binding_v1", mode="built_in_reviewed_components",
                           structure_stage="Production GA and delivery ALNS",
                           timing_stage="Two local quadratic programs on the selected fixed structure")
    bundle_directory = None
    if service_bundle is not None:
        from .assembly_workflow import load_service_bundle
        bundle_directory = getattr(service_bundle, "directory", service_bundle)
        bundle = load_service_bundle(bundle_directory, instance)
        service_factory = bundle.make_services
        service_binding.update(mode="released_llm_assembled_adapters", bundle_fingerprint=bundle.fingerprint,
                               business_sha256=bundle.manifest["business_sha256"],
                               instance_sha256=bundle.manifest["instance_sha256"],
                               services=bundle.manifest["services"], kernel_sha256=bundle.manifest["kernel_sha256"],
                               structure_stage="Released Python adapters call the reviewed GA/ALNS kernels with LLM-selected configuration")
    identity = dict(schema_version=SCHEMA_VERSION, instance_sha256=digest(instance),
                    numerical_source_sha256=numerical_source_fingerprint(), config=config.as_dict(),
                    local_service_binding=service_binding)
    controller_stream_key = [identity["instance_sha256"], config.solver_seed,
                             config.controller_seed, "random_action_alc"]
    if initial_checkpoint is not None:
        initial_checkpoint = (initial_checkpoint if isinstance(initial_checkpoint, dict)
                              else load(initial_checkpoint))
        for key, expected in (("instance_sha256",identity["instance_sha256"]),
                              ("solver_seed",config.solver_seed),("local_evaluations",config.local_evaluations),
                              ("initial_rho",config.initial_rho),("source_sha256",identity["numerical_source_sha256"]),
                              ("service_binding",service_binding.get("bundle_fingerprint",service_binding["mode"]))):
            if initial_checkpoint.get(key) != expected:
                raise ValueError("Shared checkpoint differs in " + key)
        identity["initial_checkpoint_sha256"] = digest(initial_checkpoint)
    fingerprint = digest(identity)
    started = time.perf_counter()
    try:
        if initial_checkpoint is None:
            state, evaluations = initialize(instance, config, service_factory)
        elif "error" in initial_checkpoint:
            raise InitializationFailure(initial_checkpoint["error"], initial_checkpoint["evaluations"],
                                        initial_checkpoint.get("validation"))
        else:
            state, evaluations = deepcopy(initial_checkpoint["state"]), initial_checkpoint["evaluations"]
            if digest(state) != initial_checkpoint["state_sha256"] or not audit(instance,state["actual"])["passed"]:
                raise ValueError("Shared initial state failed integrity or feasibility check")
    except InitializationFailure as exc:
        result = dict(schema_version=SCHEMA_VERSION, protocol_sha256=fingerprint,
                      status="initialization_failure", reason=str(exc), controller=config.controller,
                      rounds=0, phase="initialization", stable_count=0,
                      final=dict(feasible=False,cost=None,issues=["initialization_search_failed"]),
                      best_feasible=None,anchor=None,final_metrics=None,audit=exc.validation,
                      usage=dict(structural_evaluations=exc.evaluations,local_qp_calls=0,
                                 llm_successful_rounds=0,provider_error_rounds=0,initialization_evaluations=exc.evaluations),
                      local_service_binding=service_binding,
                      conclusion_scope="Initialization search failed; instance infeasibility was not established")
        return result
    archive, anchor, events = deepcopy(state["actual"]), None, []
    phase, phase_round, stable, changes = "structure", 0, 0, 0
    elapsed_before = float(initial_checkpoint["elapsed_seconds"]) if initial_checkpoint is not None else 0.
    usage = dict(structural_evaluations=evaluations, local_qp_calls=0, llm_successful_rounds=0,
                 provider_error_rounds=0, initialization_evaluations=evaluations)
    problem = TimingProblem(instance, anchor) if phase == "timing" else None

    def finish(status, reason, validation=None):
        result = dict(schema_version=SCHEMA_VERSION, protocol_sha256=fingerprint, status=status, reason=reason,
                      controller=config.controller, rounds=len(events), phase=phase, stable_count=stable,
                      final=state["actual"], best_feasible=archive, anchor=anchor, usage=usage,
                      final_metrics=events[-1]["metrics"] if events else None, audit=validation,
                      local_service_binding=service_binding,
                      conclusion_scope="Fixed-structure timing tolerance satisfaction" if status == "converged" else "No convergence result")
        return serial(result)

    def deadline_reached():
        return (config.max_wall_seconds is not None
                and elapsed_before + time.perf_counter() - started >= config.max_wall_seconds)

    def stop_partial(k, pool, status="resource_exhausted", reason="Wall-time limit reached during this round.",
                     provider=None):


        usage["structural_evaluations"] += sum(c["evaluations"] for _, c in pool)
        usage["local_qp_calls"] += sum(c["local_qp_calls"] for _, c in pool)
        return finish(status, reason)

    while True:
        k = len(events)+1
        elapsed = elapsed_before+time.perf_counter()-started
        if config.max_total_rounds is not None and len(events) >= config.max_total_rounds:
            return finish("resource_exhausted", "Maximum total rounds reached; tolerances were not certified.")
        if config.max_wall_seconds is not None and elapsed >= config.max_wall_seconds:
            return finish("resource_exhausted", "Wall-time limit reached; tolerances were not certified.")
        worst_eval = 2*config.local_evaluations*config.structural_candidates if phase == "structure" else 0
        numerical_only = config.controller == "llm_alc" and last_llm_round is not None and k > last_llm_round
        worst_qp = (4 if config.controller != "fixed_alc" and not numerical_only else 2) if phase == "timing" else 0
        if config.max_structural_evaluations is not None and usage["structural_evaluations"]+worst_eval > config.max_structural_evaluations:
            return finish("resource_exhausted", "Remaining candidate budget cannot cover a complete paired round.")
        if config.max_qp_calls is not None and usage["local_qp_calls"]+worst_qp > config.max_qp_calls:
            return finish("resource_exhausted", "Remaining QP budget cannot cover a complete comparison round.")
        allowed = list(ACTIONS) if phase == "structure" else (["keep", "rho_up", "rho_down"] if changes < config.max_timing_rho_changes else ["keep"])
        if numerical_only:
            allowed = ["keep"]
        lower,upper = ((config.structural_rho_min,config.structural_rho_max) if phase == "structure"
                       else (config.timing_rho_min,config.timing_rho_max))
        if state["rho"] <= lower and "rho_down" in allowed:
            allowed.remove("rho_down")
        if state["rho"] >= upper and "rho_up" in allowed:
            allowed.remove("rho_up")
        report = business_report(instance, state)
        before_hash = digest(state)
        keep = dict(action="keep", focus_orders=[], intensity=1., reason="Unchanged numerical controls.")
        pool, trials = [], []
        if phase == "structure":
            for offset in range(config.common_references):
                if deadline_reached():
                    return stop_partial(k, pool)
                candidate = structural_trial(instance, state, keep, config, config.solver_seed+k*1000+offset, service_factory)
                pool.append((f"reference_{offset+1}", candidate))
                trials.append(candidate)
            paired_seed = config.solver_seed+k*1000+config.common_references-1
            paired_reference = pool[-1][1]
        else:
            paired_seed = None
            if deadline_reached():
                return stop_partial(k, pool)
            paired_reference = timing_trial(instance, problem, state, keep, config)
            pool.append(("reference", paired_reference))
            trials.append(paired_reference)
        cached = {signature(keep): paired_reference}
        rule = None
        rule_trial = None
        rule_status = "not_used"
        if not numerical_only and config.controller == "llm_alc" and rule_policy is not None and phase == "structure":
            try:
                rule = validate(rule_policy(deepcopy(report)), instance, allowed)
                rule_status = "valid"
            except Exception as exc:
                rule_status = "rule_error:"+type(exc).__name__
            if rule is not None:
                sig = signature(rule)
                if sig not in cached:
                    if deadline_reached():
                        return stop_partial(k, pool)
                    cached[sig] = structural_trial(instance, state, rule, config, paired_seed, service_factory)
                    pool.append(("frozen_rule", cached[sig]))
                    trials.append(cached[sig])
                rule_trial = cached[sig]
        context = dict(round=k, phase=phase, allowed_actions=allowed, action_catalog=CATALOG,
                       local_service_binding=service_binding,
                       rho=state["rho"], remaining_rho_changes=max(0, config.max_timing_rho_changes-changes),
                       contract=dict(time_scale=instance["time_scale"], cost_scale=instance["cost_scale"],
                                     coupling_dimension=len(state["z"]), score_weight=config.score_weight,
                                     coupling_tolerance_hours=config.coupling_tolerance_hours,
                                     structural_rho_bounds=[config.structural_rho_min, config.structural_rho_max],
                                     timing_rho_bounds=[config.timing_rho_min, config.timing_rho_max]),
                       business_report=report, reference_trials=[dict(source=name, **summary(c)) for name, c in pool],
                       paired_reference=summary(paired_reference), rule_proposal=rule,
                       rule_trial=summary(rule_trial) if rule_trial else None,
                       history=[{key: e[key] for key in ("round", "phase", "proposal", "gate", "metrics")} for e in events],
                       local_search_reports={side: {key: val for key, val in state[side].get("service_report", state[side].get("report", {})).items()
                                                   if key != "elapsed_seconds"} for side in ("p", "d")})
        provider_status, provider_error, provider_metadata = "not_requested", None, {}
        if numerical_only:
            proposal = keep | dict(reason=f"The {last_llm_round}-round intervention window has ended. Continue with the current penalty.")
            provider_metadata = dict(status="skipped_after_cutoff", last_llm_round=last_llm_round)
        elif config.controller == "llm_alc":
            if deadline_reached():
                return stop_partial(k, pool)
            try:
                if proposer is None:
                    raise RuntimeError("No LLM provider was supplied")
                raw_proposal = proposer(serial(deepcopy(context)))
                if isinstance(raw_proposal, dict):
                    provider_metadata = deepcopy(raw_proposal.get("provider_metadata", {}))
                proposal = validate(raw_proposal, instance, allowed, retain_route_focus=service_bundle is not None)
                proposal.pop("provider_metadata", None)
                provider_status = "ok"
                usage["llm_successful_rounds"] += 1
            except Exception as exc:
                if getattr(proposer,"strict",False):
                    raise
                proposal = keep | dict(diagnosis="provider_unavailable", reason="The semantic proposal was unavailable; numerical reference trials remain active.")
                provider_status, provider_error = "provider_error", type(exc).__name__
                provider_metadata = getattr(exc, "metadata", provider_metadata)
                usage["provider_error_rounds"] += 1
                provider_code = str(provider_metadata.get("status", ""))
                if "budget_exhausted" in provider_code:
                    return stop_partial(k, pool, "resource_exhausted", "Provider budget reached: " + provider_code,
                                        provider_metadata)
                if provider_code.startswith("halted_") or provider_code in {
                    "http_401", "http_402", "http_403", "http_404", "provider_blocked"
                }:
                    return stop_partial(k, pool, "provider_failure", "Provider unavailable: " + provider_code,
                                        provider_metadata)
        elif config.controller == "adaptive_alc":
            proposal = adaptive_proposal(events, phase, allowed, config)
        elif config.controller == "rule_alc":
            proposal = validate(rule_proposal(context, events, config), instance, allowed)
        elif config.controller == "random_action_alc":
            proposal = validate(random_proposal(context, controller_stream_key), instance, allowed)
        else:
            proposal = keep
        sig = signature(proposal)
        reused = sig in cached
        if not reused:
            if deadline_reached():
                return stop_partial(k, pool)
            candidate = structural_trial(instance, state, proposal, config, paired_seed, service_factory) if phase == "structure" else timing_trial(instance, problem, state, proposal, config)
            cached[sig] = candidate
            source = {"llm_alc":"semantic", "adaptive_alc":"adaptive",
                      "rule_alc":"rule", "random_action_alc":"random_action"}[config.controller]
            pool.append((source, candidate))
            trials.append(candidate)
        proposal_trial = cached[sig]
        if phase == "structure":
            extra = config.common_references
            while len(trials) < config.structural_candidates:
                if deadline_reached():
                    return stop_partial(k, pool)
                candidate = structural_trial(instance, state, keep, config, config.solver_seed+k*1000+extra, service_factory)
                extra += 1
                pool.append((f"reference_extra_{extra-config.common_references}", candidate))
                trials.append(candidate)
        if deadline_reached():
            return stop_partial(k, pool)
        if digest(state) != before_hash:
            raise RuntimeError("A candidate mutated the common incoming coordination state")
        usage["structural_evaluations"] += sum(c["evaluations"] for c in trials)
        usage["local_qp_calls"] += sum(c["local_qp_calls"] for c in trials)
        valid_pool = [(name, candidate) for name, candidate in pool if candidate["local_valid"]]
        if not valid_pool:
            return finish("local_solver_failure", "All candidate local solves failed; the previous checkpoint is retained.")
        source, chosen = min(valid_pool, key=lambda pair: rank(pair[1]))
        for _, candidate in valid_pool:
            if candidate["actual"]["feasible"] and candidate["audit"]["passed"] and candidate["actual"]["cost"] < archive["cost"]:
                archive = deepcopy(candidate["actual"])
        previous = state
        state = advance(instance, state, chosen)
        phase_round += 1
        if phase == "timing" and state["rho"] != previous["rho"]:
            changes += 1
        metrics = convergence_metrics(instance, previous, state)
        metrics["archive_cost"] = archive["cost"]
        stable = stable+1 if passes(metrics, config) else 0
        event = dict(round=k, phase=phase, phase_round=phase_round, incoming_state_sha256=before_hash,
                     proposal=proposal, provider_status=provider_status, provider_error=provider_error,
                     provider_metadata=provider_metadata,
                     rule_status=rule_status, gate=dict(selected_source=source, applied_action=chosen["action"],
                       proposal_trial_reused=reused, paired_reference=summary(paired_reference), proposal_trial=summary(proposal_trial),
                       paired_score_difference=None if proposal_trial["score"] is None or paired_reference["score"] is None else proposal_trial["score"]-paired_reference["score"],
                       candidates={name: summary(c) for name, c in pool}),
                     metrics=metrics, stable_count=stable,
                     budget=dict(structural_evaluations_this_round=sum(c["evaluations"] for c in trials),
                                 local_qp_calls_this_round=sum(c["local_qp_calls"] for c in trials), cumulative=deepcopy(usage)))
        events.append(event)

        if phase == "structure" and phase_round >= config.structural_rounds:
            anchor = deepcopy(archive)
            validation = audit(instance, anchor)
            if not validation["passed"]:
                return finish("anchor_validation_failure", "The frozen structure failed physical validation.", validation)
            problem = TimingProblem(instance, anchor)
            phase, phase_round, stable, changes = "timing", 0, 0, 0
            response = physical_response(instance, anchor)
            state = dict(p={"response": response.copy(), "report": {"phase": "timing_initialization"}},
                         d={"response": response.copy(), "report": {"phase": "timing_initialization"}},
                         z=problem.initial_interface.copy(), up=np.zeros(problem.m), ud=np.zeros(problem.m),
                         rho=config.timing_rho, actual=anchor)
        if round_callback is not None:
            round_callback(serial(deepcopy(event)))
        if deadline_reached():
            return finish("resource_exhausted", "Wall-time limit reached at the round boundary.")
        if phase == "timing" and stable >= config.consecutive_passes:
            validation = audit(instance, state["actual"])
            if validation["passed"]:
                return finish("converged", "Coupling, public-target movement, replay, and independent physical checks passed consecutively.", validation)
            stable = 0
