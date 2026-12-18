from .operations import (initial_production,initial_delivery,decode_production,
                         decode_delivery,distance)


def serial_order_bootstrap(instance):
    sequence=sorted(range(len(instance['orders'])),key=lambda o:(instance['orders'][o]['due'],o))
    pg,dg=initial_production(instance),initial_delivery(instance)
    dg['sequence']=sequence
    for workshop in instance['workshops']:
        product=workshop['product']
        pg['shops'][product]['sequence']=[o for o in sequence if instance['orders'][o]['quantities'].get(product,0)>0]
    available={v['id']:0. for v in instance['vehicles']}
    start_floor=0.
    for o in sequence:
        order=instance['orders'][o]
        completions=[]
        for workshop in instance['workshops']:
            product=workshop['product']
            quantity=order['quantities'].get(product,0)
            if not quantity:
                continue
            shop_gene=pg['shops'][product]
            shop_gene['delay'][o]=max(0.,start_floor-order['release'])
            completion=max(start_floor,order['release'])
            for stage_id,stage in enumerate(workshop['stages']):
                eligible=[m for m in stage if m['capacity']>=quantity]
                if not eligible:
                    raise ValueError('order_product_line_too_large')
                machine=min(eligible,key=lambda m:(m['fixed_time']+m['unit_time']*quantity,m['id']))
                shop_gene['machine'][o][stage_id]=eligible.index(machine)
                completion+=machine['fixed_time']+machine['unit_time']*quantity
            completions.append(completion)
        ready=max(completions)
        quantity=sum(order['quantities'].values())
        eligible=[v for v in instance['vehicles'] if v['capacity']>=quantity]
        if not eligible:
            raise ValueError('order_too_large_for_fleet')
        choice=min(range(len(eligible)),key=lambda j:(max(ready,available[eligible[j]['id']]),
                   2*distance(instance,-1,o)/eligible[j]['speed'],eligible[j]['id']))
        vehicle=eligible[choice]
        departure=max(ready,available[vehicle['id']])
        dg['vehicle'][o]=choice
        available[vehicle['id']]=departure+2*distance(instance,-1,o)/vehicle['speed']
        start_floor=departure
    from .services import production_response,delivery_response
    production=production_response(instance,decode_production(instance,pg),None)
    delivery=delivery_response(instance,dg,None,production['inbound'])
    report={'algorithm':'deterministic warehouse-aware joint bootstrap',
            'evaluations':1,'budget':1,'global_certificate':False,
            'reason':'Independent initialization and pickup-only repair did not produce a warehouse-feasible joint schedule.',
            'construction':'Earliest-due-date singleton production; fastest eligible stage machines; next order starts after preceding pickup; earliest available eligible vehicle.'}
    production['service_report']=dict(report,role='production')
    delivery['service_report']=dict(report,role='delivery')
    return production,delivery
