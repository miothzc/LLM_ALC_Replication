from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path
from .actions import signature
from .llm import LLMProposer, ProviderFailure, ROOT


def compact_history(history):
    columns = list(history[0]["metrics"]) if history else []
    indicators, accepted = [], []
    unsuccessful = defaultdict(lambda: deque(maxlen=3))
    for record in history:
        gate, proposal = record["gate"], record["proposal"]
        indicators.append([record["round"], record["phase"], *[record["metrics"][k] for k in columns]])
        if proposal["action"] == "keep":
            continue
        item = dict(round=record["round"], phase=record["phase"], action=proposal["action"],
                    focus_orders=proposal.get("focus_orders", []), intensity=proposal.get("intensity", 1),
                    selected_source=gate["selected_source"], score_difference=gate["paired_score_difference"],
                    trial_cost=gate["proposal_trial"]["physical_cost"],
                    reference_cost=gate["paired_reference"]["physical_cost"],
                    trial_gap=gate["proposal_trial"]["gap"], reference_gap=gate["paired_reference"]["gap"],
                    trial_feasible=gate["proposal_trial"]["physical_feasible"])
        if gate["selected_source"] == "semantic":
            accepted.append(item)
        else:
            unsuccessful[(record["phase"],signature(proposal))].append(item)
    return dict(columns=["round","phase",*columns], indicators=indicators,
                latest_complete=history[-5:], accepted_nonkeep=accepted,
                unsuccessful_trials=sorted((v for group in unsuccessful.values() for v in group),
                                            key=lambda v:v["round"]))


class CompactProposer(LLMProposer):
    def __init__(self,client,orders,omit=None):
        super().__init__(client,prompt_path=ROOT / f"prompts/coordination/n{orders}.txt")
        self.omit=omit
        self.fingerprint=sha256((self.fingerprint+str(omit)+sha256(Path(__file__).read_bytes()).hexdigest()+self.system).encode()).hexdigest()
        self.consecutive_failures=0

    def __call__(self,context):
        if self.omit:
            context=dict(context,allowed_actions=[a for a in context["allowed_actions"] if a!=self.omit],
                         action_catalog={a:v for a,v in context["action_catalog"].items() if a!=self.omit})
        request={k:context[k] for k in ("action_catalog","local_service_binding","contract")}
        request.update(context)
        request["history"]=compact_history(context["history"])
        try:
            answer=super().__call__(request)
        except ProviderFailure as exc:
            self.consecutive_failures+=1
            status=exc.metadata.get("status","")
            if self.consecutive_failures>=3 and status not in {"http_401","http_402","http_403","http_404","provider_blocked"} and "budget_exhausted" not in status:
                raise ProviderFailure("Three consecutive unsuccessful adviser responses.",dict(exc.metadata,status="provider_blocked",original_status=status)) from exc
            raise
        self.consecutive_failures=0
        return answer
