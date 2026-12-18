from pathlib import Path
import json,math
from copy import deepcopy
import numpy as np

def load(path):
    inst=json.loads(Path(path).read_text(encoding='utf-8'))
    return prepare_instance(inst)

def prepare_instance(data):
    inst=deepcopy(data)
    for key in ('horizon','time_scale','cost_scale','warehouse_capacity'):
        if not math.isfinite(inst[key]) or inst[key]<=0:raise ValueError('invalid_'+key)
    if not math.isfinite(inst['storage_cost_per_line_hour']) or inst['storage_cost_per_line_hour']<0:raise ValueError('invalid_storage_cost')
    if not inst['orders'] or not inst['workshops'] or not inst['vehicles']:raise ValueError('empty_business_data')
    for collection in ('orders','vehicles'):
        ids=[item['id'] for item in inst[collection]]
        if len(set(ids))!=len(ids):raise ValueError('duplicate_'+collection+'_id')
    products=[w['product'] for w in inst['workshops']]
    if len(set(products))!=len(products):raise ValueError('duplicate_product_workshop')
    machine_ids=[]
    for workshop in inst['workshops']:
        if not workshop['stages'] or any(not stage for stage in workshop['stages']):raise ValueError('empty_production_stage')
        for stage in workshop['stages']:
            for machine in stage:
                machine_ids.append(machine['id'])
                if not math.isfinite(machine['capacity']) or machine['capacity']<=0:raise ValueError('invalid_machine_capacity')
                for key in ('fixed_time','unit_time','hour_cost','setup_cost'):
                    if not math.isfinite(machine[key]) or machine[key]<0:raise ValueError('invalid_machine_'+key)
    if len(set(machine_ids))!=len(machine_ids):raise ValueError('duplicate_machine_id')
    for vehicle in inst['vehicles']:
        for key in ('capacity','speed'):
            if not math.isfinite(vehicle[key]) or vehicle[key]<=0:raise ValueError('invalid_vehicle_'+key)
        for key in ('rental_per_trip','cost_per_distance'):
            if not math.isfinite(vehicle[key]) or vehicle[key]<0:raise ValueError('invalid_vehicle_'+key)
    for order in inst['orders']:
        if any(p not in products or not math.isfinite(q) or q<0 for p,q in order['quantities'].items()) or not any(order['quantities'].values()):raise ValueError('invalid_product_quantities')
        for key in ('release','due','penalty_per_unit_hour'):
            if not math.isfinite(order[key]) or order[key]<0:raise ValueError('invalid_order_'+key)
        if len(order['location'])!=2 or not all(math.isfinite(v) for v in order['location']):raise ValueError('invalid_customer_location')
    if len(inst['depot'])!=2 or not all(math.isfinite(v) for v in inst['depot']):raise ValueError('invalid_depot')
    inst['lines']=[{'order':o,'product':p,'quantity':q} for o,order in enumerate(inst['orders']) for p,q in order['quantities'].items() if q>0]
    inst['line_index']={f"{l['order']}:{l['product']}":j for j,l in enumerate(inst['lines'])}
    return inst

def order_ready(inst,a):
    ready=np.full(len(inst['orders']),-np.inf)
    np.maximum.at(ready,[l['order'] for l in inst['lines']],np.asarray(a))
    return ready

def inventory(inst,a,b):
    events={};viol=[];wait=[]
    for j,l in enumerate(inst['lines']):
        start=float(a[j]);end=float(b[l['order']]);q=l['quantity']
        if end<start-1e-8:viol.append('pickup_before_product_completion')
        wait.append(max(0,end-start))
        if end>start+1e-9:
            events.setdefault(round(start,9),[0.,0.])[1]+=q
            events.setdefault(round(end,9),[0.,0.])[0]+=q
    peak=0.;level=0.;trace=[]
    for t,(outbound,inbound) in sorted(events.items()):
        level-=outbound;level+=inbound;peak=max(peak,level);trace.append([t,level])
    if peak>inst['warehouse_capacity']+1e-8:viol.append('warehouse_capacity')
    return {'peak':peak,'trace':trace,'line_wait':wait,'issues':sorted(set(viol)),
            'storage_cost':inst['storage_cost_per_line_hour']*sum(wait)}

def initial_production(inst):
    n=len(inst['orders']);return {'shops':{shop['product']:{'sequence':[o for o in range(n) if inst['orders'][o]['quantities'].get(shop['product'],0)>0],
             'join':[False]*n,'machine':[[o%len(stage) for stage in shop['stages']] for o in range(n)],'delay':[0.]*n} for shop in inst['workshops']}}

def decode_production(inst,gene):
    a=np.zeros(len(inst['lines']));tasks=[];batches=[];production=setup=0.;covered=[]
    for shop in inst['workshops']:
        p=shop['product'];g=gene['shops'][p];seq=g['sequence']
        expected=[o for o,order in enumerate(inst['orders']) if order['quantities'].get(p,0)>0]
        if sorted(seq)!=expected:raise ValueError('production_line_coverage')
        cap=min(max(m['capacity'] for m in stage) for stage in shop['stages']);groups=[]
        for o in seq:
            qty=inst['orders'][o]['quantities'][p]
            if qty>cap:raise ValueError('order_product_line_too_large')
            if groups and g['join'][o] and sum(inst['orders'][i]['quantities'][p] for i in groups[-1])+qty<=cap:groups[-1].append(o)
            else:groups.append([o])
        machine_free={m['id']:0. for stage in shop['stages'] for m in stage};prev_start=0.
        for batch_id,group in enumerate(groups):
            quantity=sum(inst['orders'][o]['quantities'][p] for o in group);first=group[0]
            ready=max(inst['orders'][o]['release'] for o in group)+g['delay'][first];ends=[]
            for stage_id,stage in enumerate(shop['stages']):
                eligible=[m for m in stage if m['capacity']>=quantity];machine=eligible[g['machine'][first][stage_id]%len(eligible)]
                duration=machine['fixed_time']+machine['unit_time']*quantity
                start=max(ready,machine_free[machine['id']],prev_start if stage_id==0 else 0.)
                end=start+duration;machine_free[machine['id']]=end;ready=end
                if stage_id==0:prev_start=start
                production+=machine['hour_cost']*duration;setup+=machine['setup_cost']
                tasks.append({'product':p,'batch':batch_id,'stage':stage_id,'machine':machine['id'],
                              'orders':group,'quantity':quantity,'start':start,'end':end})
                ends.append(end)
            for o in group:
                j=inst['line_index'][f'{o}:{p}'];a[j]=ends[-1];covered.append(j)
            batches.append({'product':p,'orders':group,'quantity':quantity,'completion':ends[-1]})
    if sorted(covered)!=list(range(len(a))):raise ValueError('production_line_coverage')
    if max(a)>inst['horizon']:raise ValueError('production_horizon')
    return {'gene':deepcopy(gene),'inbound':a.tolist(),'tasks':tasks,'batches':batches,
            'production_cost':production,'setup_cost':setup,'base_cost':production+setup}

def initial_delivery(inst):
    n=len(inst['orders']);return {'sequence':list(range(n)),'join':[False]*n,'vehicle':[0]*n,'delay':[0.]*n,'release_shift':[0.]*n}

def distance(inst,i,j):
    x=inst['depot'] if i<0 else inst['orders'][i]['location'];y=inst['depot'] if j<0 else inst['orders'][j]['location']
    return math.dist(x,y)

def decode_delivery(inst,gene,inbound,departure_floor=None):
    n=len(inst['orders']);seq=gene['sequence'];a=np.array(inbound,float);ready=order_ready(inst,a)
    if sorted(seq)!=list(range(n)):raise ValueError('delivery_order_coverage')
    qty=[sum(o['quantities'].values()) for o in inst['orders']];cap=max(v['capacity'] for v in inst['vehicles']);groups=[]
    for o in seq:
        if qty[o]>cap:raise ValueError('order_too_large_for_fleet')
        if groups and gene['join'][o] and sum(qty[i] for i in groups[-1])+qty[o]<=cap:groups[-1].append(o)
        else:groups.append([o])
    fleet={v['id']:0. for v in inst['vehicles']};depart=np.zeros(n);arrive=np.zeros(n);trips=[];rent=travel=penalty=0.
    for group in groups:
        q=sum(qty[o] for o in group);first=group[0];eligible=[v for v in inst['vehicles'] if v['capacity']>=q]
        vehicle=eligible[gene['vehicle'][first]%len(eligible)]
        kit=max(ready[o] for o in group);floor=max(departure_floor[o] for o in group) if departure_floor is not None else 0.
        t=max(kit,fleet[vehicle['id']],floor)+gene['delay'][first]

        start=t;previous=-1;km=0.
        for o in group:
            leg=distance(inst,previous,o);km+=leg;t+=leg/vehicle['speed'];arrive[o]=t;depart[o]=start;previous=o
            penalty+=inst['orders'][o]['penalty_per_unit_hour']*qty[o]*max(0,t-inst['orders'][o]['due'])
        km+=distance(inst,previous,-1);t+=distance(inst,previous,-1)/vehicle['speed'];fleet[vehicle['id']]=t
        rent+=vehicle['rental_per_trip'];travel+=km*vehicle['cost_per_distance']
        trips.append({'orders':group,'route':['depot']+[inst['orders'][o]['id'] for o in group]+['depot'],
                      'vehicle':vehicle['id'],'quantity':q,'kit_ready':float(kit),'departure':float(start),'return':float(t),'distance':km})
    if max(depart)>inst['horizon']:raise ValueError('delivery_horizon')
    return {'gene':deepcopy(gene),'inbound_copy':a.tolist(),'pickup':depart.tolist(),'arrivals':arrive.tolist(),'trips':trips,
            'rental_cost':rent,'distance_cost':travel,'tardiness_cost':penalty,'cost':rent+travel+penalty}

def validate_machine_tasks(inst,plan):
    issues=[];machines={m['id']:m for w in inst['workshops'] for stage in w['stages'] for m in stage}
    for name,m in machines.items():
        tasks=sorted((t for t in plan['tasks'] if t['machine']==name),key=lambda t:t['start'])
        if any(t['quantity']>m['capacity'] or t['end']<t['start'] for t in tasks):issues.append('machine_capacity')
        if any(a['end']>b['start']+1e-8 for a,b in zip(tasks,tasks[1:])):issues.append('machine_overlap')
    return issues

def commit(inst,production,delivery):

    p=decode_production(inst,production['gene'])
    replay_gene=deepcopy(delivery['gene'])
    replay_gene['delay']=[0.]*len(inst['orders'])
    d=decode_delivery(inst,replay_gene,p['inbound'],departure_floor=delivery['pickup'])
    stock=inventory(inst,p['inbound'],d['pickup']);issues=stock['issues']+validate_machine_tasks(inst,p)
    cost=p['base_cost']+stock['storage_cost']+d['cost']
    ready=order_ready(inst,p['inbound']);own=[sum(max(0,ready[l['order']]-p['inbound'][j]) for j,l in enumerate(inst['lines']) if l['order']==o) for o in range(len(ready))]
    kit_wait=np.zeros(len(ready));vehicle_wait=np.zeros(len(ready))
    for trip in d['trips']:
        for o in trip['orders']:
            kit_wait[o]=trip['kit_ready']-ready[o];vehicle_wait[o]=trip['departure']-trip['kit_ready']
    return {'feasible':not issues,'issues':issues,'cost':cost,'production':p,'delivery':d,'warehouse':stock,
            'own_product_kitting_wait':own,'other_order_kitting_wait':kit_wait.tolist(),'vehicle_wait':vehicle_wait.tolist()}
