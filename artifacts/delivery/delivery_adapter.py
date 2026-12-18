from alc_llm.backend.services import DeliveryService
from alc_llm.backend.operations import prepare_instance

SPEC = {'role': 'delivery', 'algorithm': 'ALNS', 'strategy': 'balanced', 'component': 'alc_llm.backend.services.DeliveryService', 'code_generation_mode': 'trusted_adapter'}
PROVENANCE = 'trusted_template_with_LLM_selected_component_configuration'

def make_service(instance):
    return DeliveryService(prepare_instance(instance))

def default_advice():
    return {'strategy': SPEC['strategy']}

def solve_local(instance, *, state=None, warm_start=None, advice=None,
                budget=160, seed=1, **kwargs):
    service = make_service(instance)
    search_advice = default_advice()
    search_advice.update(advice or {})
    return service.solve(state=state, warm_start=warm_start,
                         advice=search_advice, budget=budget, seed=seed,
                         **kwargs)
