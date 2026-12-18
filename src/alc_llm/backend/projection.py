import numpy as np

def project(inst,v,w=None):
    v=np.asarray(v,float);w=np.ones(len(v)) if w is None else np.asarray(w,float)
    expected=len(inst['lines'])+len(inst['orders'])
    if v.shape!=(expected,) or w.shape!=(expected,):raise ValueError('projection_dimension_mismatch')
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(w)) or np.any(w<=0):raise ValueError('invalid_projection')
    L=len(inst['lines']);z=np.zeros(len(v));H=inst['horizon']/inst['time_scale']
    for o in range(len(inst['orders'])):
        js=[j for j,l in enumerate(inst['lines']) if l['order']==o];q=L+o
        def derivative(t):return w[q]*(t-v[q])+sum(w[j]*(t-v[j]) for j in js if v[j]>t)
        lo,hi=0.,H
        for _ in range(48):
            mid=(lo+hi)/2
            if derivative(mid)>0:hi=mid
            else:lo=mid
        t=(lo+hi)/2;z[q]=t;z[js]=np.clip(v[js],0,t)
    return z
