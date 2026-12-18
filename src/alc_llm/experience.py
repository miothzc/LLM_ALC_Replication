from pathlib import Path
from .actions import CATALOG
from .llm import ROOT, english_contract, ProviderFailure
from .serialization import load, save, digest


def induce(run_dirs, client, output_path):
    records = []
    allowed = {}
    for directory in run_dirs:
        directory = Path(directory)
        split = load(directory / "dataset_split.json")
        if split.get("split") != "train":
            raise ValueError("Experience induction accepts explicitly designated training runs only")
        protocol, study = load(directory / "protocol.json"), load(directory / "study.json")
        rounds = [load(p) for p in sorted((directory / "rounds").glob("*.json"))]
        run_id = split.get("run_id") or directory.name
        if run_id in allowed:
            raise ValueError("Training run identifiers must be unique")
        allowed[run_id] = {r["round"] for r in rounds}
        records.append(dict(run_id=run_id, protocol=protocol, final_status=study["status"],
                            iterations=[{k:r[k] for k in ("round", "phase", "proposal", "gate", "metrics")} for r in rounds]))
    if not records:
        raise ValueError("At least one completed training run is required")
    context = dict(training_runs=records, action_catalog=CATALOG)
    english_contract(context)
    system = (ROOT / "prompts/offline_experience.txt").read_text(encoding="utf-8")
    response = client.call(system, context)
    if response["metadata"]["status"] != "ok":
        raise ProviderFailure("Experience induction failed", response["metadata"])
    memory = response["payload"]
    english_contract(memory)
    if memory.get("schema_version") != "experience_v1" or memory.get("origin") != "llm_induction" or memory.get("language") != "en" or set(memory.get("training_run_ids", [])) != set(allowed):
        raise ValueError("Invalid experience provenance")
    ids = set()
    for rule in memory.get("rules", []):
        if not isinstance(rule.get("rule_id"), str) or rule["rule_id"] in ids or rule.get("suggested_action") not in CATALOG:
            raise ValueError("Invalid rule identity or action")
        ids.add(rule["rule_id"])
        for key in ("condition", "rationale", "counterexample"):
            if not isinstance(rule.get(key), str) or not rule[key].strip():
                raise ValueError("A conditional rule and counterexample are required")
        refs = rule.get("evidence_refs")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Rules need training evidence")
        for ref in refs:
            if not isinstance(ref, dict) or set(ref) != {"run_id", "round"} or ref["run_id"] not in allowed or type(ref["round"]) is not int or ref["round"] not in allowed[ref["run_id"]]:
                raise ValueError("Unknown paired run and iteration evidence reference")
    memory["induction_metadata"] = response["metadata"]
    memory["training_context_sha256"] = digest(context)
    memory["training_instance_fingerprints"] = [r["protocol"].get("instance_sha256") for r in records]
    memory["prompt_sha256"] = digest(system)
    save(output_path, memory)
    return memory
