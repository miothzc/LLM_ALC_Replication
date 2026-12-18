from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from .provider_transport import RuntimeClient

ROOT = Path(__file__).resolve().parents[2]
DIAGNOSES = {"local_lock", "oscillation", "insufficient_search", "capacity_pressure",
             "consolidation_tradeoff", "progressing", "insufficient_evidence"}
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


class ProviderFailure(RuntimeError):
    def __init__(self, reason, metadata=None):
        super().__init__(reason)
        self.metadata = dict(metadata or {}, validation_error=reason)


def english_contract(value):
    if CJK.search(json.dumps(value, ensure_ascii=False, allow_nan=False)):
        raise ValueError("Non-English CJK text in the publication trace")


def pointer(document, path):
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("Evidence requires an absolute JSON pointer")
    value = document
    for part in path[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def validate_proposal(proposal, context):
    if not isinstance(proposal, dict):
        raise ValueError("Proposal must be an object")
    required = {"round", "phase", "action", "focus_orders", "intensity", "diagnosis",
                "reason", "prediction", "evidence", "rule_ids"}
    if set(proposal) != required:
        raise ValueError("Proposal fields do not match the English protocol")
    english_contract(proposal)
    if type(proposal["round"]) is not int or proposal["round"] != context["round"] or proposal["phase"] != context["phase"]:
        raise ValueError("Proposal belongs to another iteration")
    if proposal["action"] not in context["allowed_actions"] or proposal["diagnosis"] not in DIAGNOSES:
        raise ValueError("Unsupported action or diagnosis")
    intensity = proposal["intensity"]
    if isinstance(intensity, bool) or not isinstance(intensity, (float, int)) or not math.isfinite(intensity) or intensity not in (0.5, 1.0):
        raise ValueError("Intensity must be 0.5 or 1.0")
    ids = {r["order_id"] for r in context.get("business_report", {}).get("all_orders", [])}
    focus = proposal["focus_orders"]
    if not isinstance(focus, list) or len(focus) > 6 or any(not isinstance(o, str) or o not in ids for o in focus) or len(set(focus)) != len(focus):
        raise ValueError("Unknown or duplicated order identifier")
    for key in ("reason", "prediction"):
        if not isinstance(proposal[key], str) or len(proposal[key].split()) < 5:
            raise ValueError("A checkable English decision explanation is required")
    evidence = proposal["evidence"]
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("At least one observed evidence item is required")
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"path", "value"}:
            raise ValueError("Invalid evidence item")
        try:
            actual = pointer(context, item["path"])
        except (ValueError, KeyError, IndexError, TypeError):
            raise ValueError("Evidence pointer does not resolve") from None
        if isinstance(actual, (dict, list)) or type(actual) != type(item["value"]) and not (type(actual) in (int, float) and type(item["value"]) in (int, float)) or actual != item["value"]:
            raise ValueError("Evidence value does not match the observation")
    rule_ids = {r["rule_id"] for r in context.get("experience_memory", {}).get("rules", [])}
    if not isinstance(proposal["rule_ids"], list) or any(not isinstance(v, str) or v not in rule_ids for v in proposal["rule_ids"]):
        raise ValueError("Unknown experience rule")
    return proposal


class LLMProposer:
    def __init__(self, client: RuntimeClient, memory_path=None, prompt_path=None, ablation="full"):
        if ablation not in {"full", "no_history", "numeric_only"}:
            raise ValueError("Unknown semantic ablation")
        self.ablation = ablation
        self.client = client
        self.system = Path(prompt_path or ROOT / "prompts/online_coordinator.txt").read_text(encoding="utf-8")
        self.memory = {"schema_version": "experience_v1", "language": "en", "origin": "empty",
                       "training_run_ids": [], "rules": []}
        if memory_path:
            self.memory = json.loads(Path(memory_path).read_text(encoding="utf-8"))
            if self.memory.get("language") != "en" or self.memory.get("schema_version") != "experience_v1":
                raise ValueError("Expected a versioned English experience memory")
            if self.memory.get("rules") and (self.memory.get("origin") != "llm_induction" or not self.memory.get("training_run_ids")):
                raise ValueError("Nonempty experience memory needs LLM induction and training provenance")
        english_contract(self.memory)
        implementation = {name:hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                          for name in ("llm.py", "provider_transport.py")}
        self.fingerprint = hashlib.sha256(json.dumps({"prompt": self.system, "memory": self.memory,
                         "model": client.model, "thinking": client.thinking, "reasoning_effort":client.reasoning_effort,
                         "max_tokens": client.max_tokens, "implementation":implementation, "ablation":ablation}, sort_keys=True).encode()).hexdigest()

    def __call__(self, context):
        request = dict(context, experience_memory=self.memory)
        if self.ablation == "no_history":
            request["history"] = []
        if self.ablation == "numeric_only":
            request["allowed_actions"] = [a for a in context["allowed_actions"] if a in {"keep", "rho_up", "rho_down"}]
        request["ablation"] = self.ablation
        catalog = [{"path":"/rho", "value":request["rho"]}]
        for prefix in ("/business_report/features", "/paired_reference"):
            try:
                values = pointer(request, prefix)
            except (KeyError, ValueError):
                continue
            for key, value in values.items():
                if value is None or isinstance(value, (str, bool, int, float)):
                    catalog.append({"path":prefix+"/"+key, "value":value})
        request["evidence_catalog"] = catalog
        english_contract(request)
        result = self.client.call(self.system, request)
        metadata = dict(result["metadata"], policy_fingerprint=self.fingerprint,
                        experience_rule_count=len(self.memory.get("rules", [])))
        if metadata["status"] != "ok":
            raise ProviderFailure("Provider did not return a usable proposal", metadata)
        try:
            proposal = validate_proposal(result["payload"], request)
        except (ValueError, TypeError, KeyError) as exc:
            raise ProviderFailure(str(exc), metadata) from None
        return dict(proposal, provider_metadata=metadata)
