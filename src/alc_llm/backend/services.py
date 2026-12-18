from dataclasses import dataclass
from copy import deepcopy
import math,random,time,json
import numpy as np
from .operations import *

@dataclass
class Coordination:
    target:np.ndarray
    scaled_dual:np.ndarray
    rho:float
    weights:np.ndarray|None=None
    @property
    def w(self):return np.ones(len(self.target)) if self.weights is None else self.weights
    @property
    def center(self):return self.target-self.scaled_dual

def merit(inst,cost,response,state):
    if state is None:return cost/inst['cost_scale']
    diff=np.array(response)/inst['time_scale']-state.target
    return cost/inst['cost_scale']+float(state.rho*((state.w*state.scaled_dual)@diff+.5*(state.w*diff)@diff)/len(diff))

def production_response(inst,plan,state):
    a=np.array(plan['inbound']);ready=order_ready(inst,a);n=len(ready);L=len(a)
    if state is None:b=ready.copy()
    else:
        center=state.center[L:]*inst['time_scale']
        counts=np.array([sum(l['order']==o for l in inst['lines']) for o in range(n)])
        derivative=counts*inst['storage_cost_per_line_hour']/inst['cost_scale']
        b=np.maximum(ready,center-derivative*inst['time_scale']**2*len(state.target)/(state.rho*state.w[L:]))
        b=np.minimum(b,inst['horizon'])
    stock=inventory(inst,a,b)
    if stock['issues']:


        b=ready.copy();stock=inventory(inst,a,b)
    if stock['issues']:raise ValueError('local_warehouse_infeasible')
    response=np.r_[a,b];cost=plan['base_cost']+stock['storage_cost']
    return dict(plan,pickup_copy=b.tolist(),warehouse=stock,cost=cost,response=response.tolist(),merit=merit(inst,cost,response,state))

def priority_seed(inst,gene,advice,state):
    g=deepcopy(gene);focus=set(advice.get('focus_orders',[]));requested={r['order_id']:r['value'] for r in advice.get('time_requests',[])}
    strategy=advice.get('strategy','balanced')
    for shop in inst['workshops']:
        p=shop['product'];s=g['shops'][p];seq=s['sequence']
        if strategy=='advance_completion':seq.sort(key=lambda o:(inst['orders'][o]['id'] not in focus,inst['orders'][o]['due']))
        if strategy=='reduce_batches':
            for o in seq:s['join'][o]=True
        if strategy in ('synchronize_kitting','smooth_inventory'):
            for o in seq:
                if not focus or inst['orders'][o]['id'] in focus:
                    j=inst['line_index'][f'{o}:{p}'];desired=state.center[j]*inst['time_scale'] if state is not None else 0.
                    desired=requested.get(inst['orders'][o]['id'],desired)

                    s['delay'][o]=max(0.,min(4.,desired-2.5))
    return g

def mutate_production(inst,gene,rng,advice):
    g=deepcopy(gene);active=[w for w in inst['workshops'] if g['shops'][w['product']]['sequence']]
    if not active:return g
    shop=rng.choice(active);s=g['shops'][shop['product']];seq=s['sequence'];op=rng.randrange(5)
    if len(seq)>1 and op in (0,1):
        a,b=rng.sample(range(len(seq)),2)
        if op==0:seq[a],seq[b]=seq[b],seq[a]
        else:seq.insert(b,seq.pop(a))
    elif op==2:
        o=rng.choice(seq);s['join'][o]=not s['join'][o]
    elif op==3:
        o=rng.choice(seq);stage=rng.randrange(len(shop['stages']));s['machine'][o][stage]=rng.randrange(len(shop['stages'][stage]))
    else:
        o=rng.choice(seq);s['delay'][o]=max(0.,min(4.,s['delay'][o]+rng.choice([-.5,-.25,.25,.5])))
    return g

def crossover_production(a,b,rng):
    child=deepcopy(a)
    for p,s in child['shops'].items():
        seq=s['sequence'];other=b['shops'][p]
        if not seq:continue
        chosen=set(rng.sample(range(len(seq)),max(1,len(seq)//2)))
        keep={seq[j] for j in chosen};missing=iter(o for o in other['sequence'] if o not in keep)
        s['sequence']=[seq[j] if j in chosen else next(missing) for j in range(len(seq))]
        if rng.random()<.5:s['join']=deepcopy(other['join'])
        if rng.random()<.5:s['machine']=deepcopy(other['machine'])
        if rng.random()<.5:s['delay']=deepcopy(other['delay'])
    return child

def constructive_production(inst,state,mode):
    g=initial_production(inst)
    for shop in inst['workshops']:
        product=shop['product'];s=g['shops'][product]
        if state is not None and mode==0:
            s['sequence'].sort(key=lambda o:state.center[inst['line_index'][f'{o}:{product}']])
        else:s['sequence'].sort(key=lambda o:(inst['orders'][o]['due'],o))
        for o in s['sequence']:
            s['join'][o]=True
            if mode==1:s['machine'][o]=[0]*len(shop['stages'])
    return g

def constructive_delivery(inst,inbound,mode):
    g=initial_delivery(inst);ready=order_ready(inst,inbound)
    if mode==0:g['sequence'].sort(key=lambda o:(ready[o],math.atan2(inst['orders'][o]['location'][1],inst['orders'][o]['location'][0])))
    else:g['sequence'].sort(key=lambda o:(int((math.atan2(inst['orders'][o]['location'][1],inst['orders'][o]['location'][0])+math.pi) / (math.pi/2)),ready[o]))
    for position,o in enumerate(g['sequence']):
        g['join'][o]=True
        g['vehicle'][o]=position%len(inst['vehicles'])
    return g

class ProductionService:
    name='enterprise batch production GA'
    def __init__(self,inst):self.inst=inst;self.calls=0;self.last_evaluations=0
    def solve(self,state=None,warm_start=None,advice=None,budget=160,seed=1):
        if isinstance(budget,bool) or not isinstance(budget,int) or budget<1:raise ValueError('budget must be a positive integer')
        self.last_evaluations=0
        self.calls+=1;start=time.perf_counter();inst=self.inst;rng=random.Random(seed);advice=advice or {};evaluations=0;pool=[]
        trace=[];seen=set();valid_count=0;best_seen=float('inf')
        def evaluate(g):
            nonlocal evaluations,valid_count,best_seen
            if evaluations>=budget:return None
            evaluations+=1
            self.last_evaluations=evaluations
            seen.add(json.dumps(g,sort_keys=True))
            try:
                result=production_response(inst,decode_production(inst,g),state)
                valid_count+=1;best_seen=min(best_seen,result['merit'])
            except ValueError:result=None
            trace.append([evaluations,None if not math.isfinite(best_seen) else best_seen])
            return result
        base=initial_production(inst) if warm_start is None else warm_start['gene']
        for g in (base,priority_seed(inst,base,advice,state),initial_production(inst),constructive_production(inst,state,0),constructive_production(inst,state,1)):
            r=evaluate(g)
            if r:pool.append(r)
        while evaluations<min(budget,24):
            r=evaluate(mutate_production(inst,rng.choice(pool)['gene'] if pool else base,rng,advice))
            if r:pool.append(r)
        if not pool:raise RuntimeError('No local production schedule found within budget')
        warm_merit=next((r['merit'] for r in pool if r['gene']==base),None)
        while evaluations<budget:
            pool.sort(key=lambda r:r['merit']);elite=pool[:min(12,len(pool))]
            parent=min(rng.choices(elite,k=3),key=lambda r:r['merit']);other=rng.choice(elite)
            gene=crossover_production(parent['gene'],other['gene'],rng)
            r=evaluate(mutate_production(inst,gene,rng,advice))
            if r:pool.append(r)
            pool=sorted(pool,key=lambda r:r['merit'])[:24]
        result=deepcopy(min(pool,key=lambda r:r['merit']))
        result['service_report']={'algorithm':self.name,'evaluations':evaluations,'budget':budget,'seed':seed,
                                 'best_merit_trace':trace,'valid_candidates':valid_count,'unique_candidates':len(seen),
                                 'warm_merit_recomputed':warm_merit,'merit':result['merit'],
                                 'elapsed_seconds':time.perf_counter()-start,'global_certificate':False}
        return result

def delivery_response(inst,gene,state,actual_inbound=None):
    L=len(inst['lines'])
    a=np.array(actual_inbound,float) if state is None else np.clip(state.center[:L]*inst['time_scale']+np.array([gene.get('release_shift',[0.]*len(inst['orders']))[l['order']] for l in inst['lines']]),0,inst['horizon'])
    d=decode_delivery(inst,gene,a);response=np.r_[a,d['pickup']]
    return dict(d,response=response.tolist(),merit=merit(inst,d['cost'],response,state))

def guided_delivery(inst,gene,advice,inbound):
    g=deepcopy(gene);strategy=advice.get('strategy','balanced');focus=set(advice.get('focus_orders',[]));ready=order_ready(inst,inbound)
    if strategy in ('advance_pickup','route_regroup'):
        g['sequence'].sort(key=lambda o:(inst['orders'][o]['id'] not in focus,ready[o] if strategy=='advance_pickup' else math.atan2(inst['orders'][o]['location'][1],inst['orders'][o]['location'][0])))
    if strategy=='reduce_routes':g['join']=[True]*len(g['join'])
    if strategy=='advance_pickup':g['join']=[False if inst['orders'][o]['id'] in focus else x for o,x in enumerate(g['join'])];g['delay']=[0.]*len(g['delay'])
    if strategy=='vehicle_upgrade':g['vehicle']=[next((j for j,v in enumerate(inst['vehicles']) if v['capacity']==max(v['capacity'] for v in inst['vehicles'])),0)]*len(g['vehicle'])
    for request in advice.get('time_requests',[]):
        o=next(i for i,order in enumerate(inst['orders']) if order['id']==request['order_id'])
        if request['kind']=='pickup':g['delay'][o]=max(0.,min(4.,request['value']-ready[o]))
        else:g['release_shift'][o]=max(-3.,min(3.,request['value']-ready[o]))
    return g

class DeliveryService:
    name='enterprise heterogeneous-fleet ALNS'
    def __init__(self,inst):self.inst=inst;self.calls=0;self.last_evaluations=0
    def repair_singleton(self,inbound):
        self.calls+=1;self.last_evaluations=0;inst=self.inst;ready=order_ready(inst,inbound)
        first=initial_delivery(inst);first['sequence'].sort(key=lambda o:(ready[o],o))
        available={v['id']:0. for v in inst['vehicles']}
        for o in first['sequence']:
            quantity=sum(inst['orders'][o]['quantities'].values())
            eligible=[v for v in inst['vehicles'] if v['capacity']>=quantity]
            if not eligible:raise ValueError('order_too_large_for_fleet')
            def vehicle_key(index):
                vehicle=eligible[index];departure=max(float(ready[o]),available[vehicle['id']])
                return (departure,departure+2*distance(inst,-1,o)/vehicle['speed'],
                        vehicle['rental_per_trip']+2*distance(inst,-1,o)*vehicle['cost_per_distance'],index)
            choice=min(range(len(eligible)),key=vehicle_key);vehicle=eligible[choice]
            first['vehicle'][o]=choice
            available[vehicle['id']]=max(float(ready[o]),available[vehicle['id']])+2*distance(inst,-1,o)/vehicle['speed']
        fallback=initial_delivery(inst)
        fallback['vehicle']=[o%len(inst['vehicles']) for o in fallback['sequence']]
        candidates=[];errors=[]
        for name,gene in (('ready_time_earliest_vehicle',first),('index_order_round_robin',fallback)):
            self.last_evaluations+=1
            try:
                result=delivery_response(inst,gene,None,inbound)
                stock=inventory(inst,inbound,result['pickup'])
                candidates.append((name,result,stock))
                if not stock['issues']:break
            except ValueError as exc:errors.append(type(exc).__name__+': '+str(exc))
        if not candidates:raise RuntimeError('Singleton bootstrap candidates failed: '+'; '.join(errors))
        name,result,stock=min(candidates,key=lambda item:(bool(item[2]['issues']),item[2]['peak'],item[1]['cost']))
        result['service_report']={'algorithm':'deterministic singleton bootstrap repair',
            'evaluations':self.last_evaluations,'budget':2,'selected_construction':name,
            'warehouse_peak':stock['peak'],'candidate_errors':errors,'global_certificate':False}
        return result
    def solve(self,state=None,warm_start=None,advice=None,budget=160,seed=1,actual_inbound=None):
        if isinstance(budget,bool) or not isinstance(budget,int) or budget<1:raise ValueError('budget must be a positive integer')
        self.last_evaluations=0
        self.calls+=1;inst=self.inst;rng=random.Random(seed);start=time.perf_counter();advice=advice or {};evals=0
        trace=[];seen=set();valid_count=0;best_seen=float('inf');rewards=[0.]*4
        def evaluate(g):
            nonlocal evals,valid_count,best_seen
            if evals>=budget:return None
            evals+=1
            self.last_evaluations=evals
            seen.add(json.dumps(g,sort_keys=True))
            try:
                result=delivery_response(inst,g,state,actual_inbound)
                valid_count+=1;best_seen=min(best_seen,result['merit'])
            except ValueError:result=None
            trace.append([evals,None if not math.isfinite(best_seen) else best_seen])
            return result
        base=initial_delivery(inst) if warm_start is None else warm_start['gene']
        a=actual_inbound if state is None else state.center[:len(inst['lines'])]*inst['time_scale']
        initial=[r for g in (base,guided_delivery(inst,base,advice,a),initial_delivery(inst),constructive_delivery(inst,a,0),constructive_delivery(inst,a,1)) if (r:=evaluate(g)) is not None]
        if not initial:raise RuntimeError('No local delivery schedule found within budget')
        current=best=min(initial,key=lambda r:r['merit']);warm_merit=next((r['merit'] for r in initial if r['gene']==base),None)
        weights=[1.,1.,1.,1.];uses=[0]*4;temp=.2
        while evals<budget:
            destroy=rng.choices(range(4),weights=weights)[0];uses[destroy]+=1;g=deepcopy(current['gene']);seq=g['sequence']
            count=max(1,len(seq)//3)
            if destroy==0:removed=rng.sample(seq,count)
            elif destroy==1:
                anchor=rng.choice(seq);removed=sorted(seq,key=lambda o:distance(inst,anchor,o))[:count]
            elif destroy==2:removed=sorted(seq,key=lambda o:max(0,current['arrivals'][o]-inst['orders'][o]['due']),reverse=True)[:count]
            else:removed=[o for o in seq if inst['orders'][o]['id'] in advice.get('focus_orders',[])][:count] or rng.sample(seq,count)
            seq[:]=[o for o in seq if o not in removed]


            for o in removed:
                if rng.random()<.65:
                    pos=min(range(len(seq)+1),key=lambda j:distance(inst,seq[j-1] if j else -1,o)+distance(inst,o,seq[j] if j<len(seq) else -1)-distance(inst,seq[j-1] if j else -1,seq[j] if j<len(seq) else -1))
                else:pos=rng.randrange(len(seq)+1)
                seq.insert(pos,o)
                if rng.random()<.5:g['join'][o]=not g['join'][o]
                if rng.random()<.35:g['vehicle'][o]=rng.randrange(len(inst['vehicles']))
                if rng.random()<.2:g['delay'][o]=rng.choice([0.,.25,.5,1.])
                if state is not None and rng.random()<.35:g['release_shift'][o]=max(-3.,min(3.,g['release_shift'][o]+rng.choice([-.5,-.25,.25,.5])))
            candidate=evaluate(g);reward=1.
            if candidate:
                delta=candidate['merit']-current['merit']
                if candidate['merit']<best['merit']:best=candidate;reward=4.
                elif delta<0:reward=3.
                if delta<=0 or rng.random()<math.exp(-min(700,max(0,delta)/max(temp,1e-8))):current=candidate;reward=max(reward,2.)
            rewards[destroy]+=reward
            weights[destroy]=.85*weights[destroy]+.15*reward;temp*=.985
        best=deepcopy(best);best['service_report']={'algorithm':self.name,'evaluations':evals,'budget':budget,'seed':seed,
            'best_merit_trace':trace,'valid_candidates':valid_count,'unique_candidates':len(seen),'operator_reward_totals':rewards,
            'destroy_operator_uses':uses,'operator_weights':weights,'warm_merit_recomputed':warm_merit,'merit':best['merit'],
            'elapsed_seconds':time.perf_counter()-start,'global_certificate':False}
        return best
