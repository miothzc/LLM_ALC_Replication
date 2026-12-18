from collections import Counter,defaultdict
import math
import numpy as np
from .operations import distance,inventory

def _audit(inst,actual,tol=1e-5):
 issues=[];tasks=actual['tasks'];trips=actual['trips'];N=len(inst['orders']);L=len(inst['lines'])
 machines={m['id']:(w['product'],s,m) for w in inst['workshops'] for s,stage in enumerate(w['stages']) for m in stage}
 stages={w['product']:len(w['stages']) for w in inst['workshops']};stagecover=Counter();groups=defaultdict(list);by_machine=defaultdict(list);completion={};p_cost=0.
 for t in tasks:
  if t['machine'] not in machines:issues.append('unknown_machine');continue
  prod,stage,m=machines[t['machine']];orders=t['orders'];qty=sum(inst['orders'][o]['quantities'].get(t['product'],0) for o in orders)
  if prod!=t['product'] or stage!=t['stage']:issues.append('machine_eligibility')
  if len(set(orders))!=len(orders) or qty>m['capacity'] or qty!=t['quantity']:issues.append('batch_capacity_or_membership')
  duration=m['fixed_time']+m['unit_time']*qty
  if abs(t['end']-t['start']-duration)>tol:issues.append('processing_duration')
  if t['start'] < -tol:issues.append('negative_task_start')
  if stage==0 and t['start']<max(inst['orders'][o]['release'] for o in orders)-tol:issues.append('release')
  for o in orders:
   stagecover[(t['product'],stage,o)]+=1
   if stage==stages[t['product']]-1:completion[(o,t['product'])]=t['end']
  groups[(t['product'],t['batch'])].append(t);by_machine[t['machine']].append(t)
  p_cost+=m['hour_cost']*duration+m['setup_cost']
 for line in inst['lines']:
  for stage in range(stages[line['product']]):
   if stagecover[(line['product'],stage,line['order'])]!=1:issues.append('product_stage_coverage')
 for seq in groups.values():
  seq.sort(key=lambda t:t['stage'])
  for a,b in zip(seq,seq[1:]):
   if a['orders']!=b['orders'] or a['end']>b['start']+tol:issues.append('stage_precedence')
 for seq in by_machine.values():
  seq.sort(key=lambda t:t['start'])
  if any(a['end']>b['start']+tol for a,b in zip(seq,seq[1:])):issues.append('machine_overlap')
 inbound=[completion[(l['order'],l['product'])] for l in inst['lines']]
 if max(inbound)>inst['horizon']+tol:issues.append('production_horizon')
 fleet={v['id']:v for v in inst['vehicles']};reuse=defaultdict(list);coverage=Counter();pickup=np.zeros(N);arrivals=np.zeros(N);delivery_cost=0.
 for trip in trips:
  v=fleet[trip['vehicle']];orders=trip['orders'];qty=sum(sum(inst['orders'][o]['quantities'].values()) for o in orders)
  if qty>v['capacity']:issues.append('vehicle_capacity')
  departure=trip['departure'];time=departure;previous=-1;km=0.
  if departure< -tol or departure>inst['horizon']+tol:issues.append('departure_horizon')
  for o in orders:
   coverage[o]+=1;pickup[o]=departure
   if any(inbound[j]>departure+tol for j,l in enumerate(inst['lines']) if l['order']==o):issues.append('loading_before_ready')
   leg=distance(inst,previous,o);km+=leg;time+=leg/v['speed'];arrivals[o]=time;previous=o
  leg=distance(inst,previous,-1);km+=leg;time+=leg/v['speed'];reuse[v['id']].append((departure,time))
  if abs(time-trip['return_time'])>tol:issues.append('vehicle_return')
  if abs(km-trip['distance'])>tol:issues.append('route_distance')
  delivery_cost+=v['rental_per_trip']+v['cost_per_distance']*km
 if any(coverage[o]!=1 for o in range(N)):issues.append('delivery_coverage')
 for seq in reuse.values():
  seq.sort()
  if any(a[1]>b[0]+tol for a,b in zip(seq,seq[1:])):issues.append('vehicle_overlap')

 raw_stock=inventory(inst,inbound,pickup);times=sorted(set(inbound+pickup.tolist()));clusters={};base=None
 for t in times:
  if base is None or t-base>tol:base=t
  clusters[t]=base
 stock=inventory(inst,[clusters[x] for x in inbound],[clusters[x] for x in pickup])
 issues+=stock['issues']
 storage=inst['storage_cost_per_line_hour']*sum(max(0,pickup[l['order']]-inbound[j]) for j,l in enumerate(inst['lines']))
 late=sum(o['penalty_per_unit_hour']*sum(o['quantities'].values())*max(0,arrivals[k]-o['due']) for k,o in enumerate(inst['orders']))
 cost=p_cost+delivery_cost+storage+late
 if abs(cost-actual['cost'])>1e-5:issues.append('cost_recalculation')
 if np.max(np.abs(np.array(inbound)-actual['inbound']))>tol:issues.append('interface_actual_completion')
 if np.max(np.abs(pickup-actual['pickup']))>tol or np.max(np.abs(arrivals-actual['arrivals']))>tol:issues.append('interface_actual_delivery')
 return {'passed':not issues,'issues':sorted(set(issues)),'time_tolerance_hours':tol,'warehouse_peak':stock['peak'],'raw_floating_point_warehouse_peak':raw_stock['peak'],'recomputed_cost':cost,'cost_error':cost-actual['cost'],'checks':['product coverage','stage coverage','batch capacity','eligible machines','durations','release','precedence','machine nonoverlap','route coverage','vehicle capacity','loading readiness','travel times','vehicle reuse','warehouse event sweep','horizon','independent cost']}

def audit(inst, actual, tol=1e-5):
 from copy import deepcopy
 actual=deepcopy(actual)
 def finite(value):
  if isinstance(value,(float,np.floating)):return math.isfinite(value)
  if isinstance(value,dict):return all(finite(v) for v in value.values())
  if isinstance(value,(list,tuple,np.ndarray)):return all(finite(v) for v in value)
  return True
 if not finite(actual):return {'passed':False,'issues':['nonfinite_schedule']}
 if 'production' in actual:
  p,d=actual['production'],actual['delivery']
  actual.update(tasks=p['tasks'],trips=d['trips'],inbound=p['inbound'],pickup=d['pickup'],arrivals=d['arrivals'])
 for trip in actual.get('trips',[]):
  if 'return_time' not in trip and 'return' in trip:trip['return_time']=trip['return']
 try:
  result=_audit(inst,actual,tol)
 except (KeyError,IndexError,ValueError,TypeError) as exc:
  return {'passed':False,'issues':['malformed_schedule:'+type(exc).__name__]}
 if not actual.get('feasible',False):
  result['passed']=False
  result['issues']=sorted(set(result['issues']+actual.get('issues',[])+['schedule_marked_infeasible']))
 return result
