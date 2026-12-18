from pathlib import Path
import sys,json
from copy import deepcopy
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import osqp
from .operations import inventory,order_ready,distance

class LocalQP:
 def __init__(self,n,m):
  self.n=n;self.m=m;self.S=np.zeros((m,n));self.c=np.zeros(m);self.q=np.zeros(n);self.rows=[];self.lo=[];self.hi=[];self.constant=0.
 def constraint(self,row,lo=-np.inf,hi=np.inf):self.rows.append(np.asarray(row));self.lo.append(lo);self.hi.append(hi)
 def ge(self,j,k=None,value=0):
  row=np.zeros(self.n);row[j]=1
  if k is not None:row[k]-=1
  self.constraint(row,lo=value)
 def finalize(self):self.A=sparse.csc_matrix(np.array(self.rows));self.lo=np.array(self.lo);self.hi=np.array(self.hi)
 def solve(self,z,u,rho,T):
  center=T*(z-u);scale=rho/(self.m*T*T)
  P=sparse.csc_matrix(scale*self.S.T@self.S);q=self.q+scale*self.S.T@(self.c-center)
  solver=osqp.OSQP();solver.setup(P=P,q=q,A=self.A,l=self.lo,u=self.hi,verbose=False,eps_abs=1e-8,eps_rel=1e-8,max_iter=100000,polishing=True,adaptive_rho=False,rho=.1)
  if hasattr(self,'last'):solver.warm_start(x=self.last)
  result=solver.solve(raise_error=False)
  if result.info.status!='solved':raise RuntimeError('QP '+result.info.status)
  self.last=result.x.copy();response=self.S@result.x+self.c
  violation=float(max(0,np.max(self.lo-self.A@result.x),np.max(self.A@result.x-self.hi)))
  if violation>1e-5:raise RuntimeError('QP primal feasibility check failed')
  return {'x':result.x,'response':response,'cost_scaled':float(self.q@result.x+self.constant),'report':{'status':result.info.status,'iterations':result.info.iter,'local_primal_residual':result.info.prim_res,'local_dual_residual':result.info.dual_res,'constraint_violation_hours':violation}}

class TimingProblem:
 def __init__(self,inst,anchor):
  if not anchor['feasible']:raise ValueError('anchor must be feasible')
  self.inst=inst;self.anchor=deepcopy(anchor);self.L=L=len(inst['lines']);self.N=N=len(inst['orders']);self.m=m=L+N;self.T=inst['time_scale'];self.C=inst['cost_scale']
  tasks=anchor['production']['tasks'];self.tasks=tasks;nt=len(tasks);self.nt=nt;self.durations=np.array([t['end']-t['start'] for t in tasks]);p=LocalQP(nt+N,m)
  for j,l in enumerate(inst['lines']):
   candidates=[i for i,t in enumerate(tasks) if t['product']==l['product'] and l['order'] in t['orders']]
   idx=max(candidates,key=lambda i:tasks[i]['stage']);p.S[j,idx]=1;p.c[j]=self.durations[idx]
  for o in range(N):p.S[L+o,nt+o]=1
  for j in range(p.n):
   row=np.eye(p.n)[j];p.constraint(row,lo=0,hi=inst['horizon'])
  for i,t in enumerate(tasks):
   if t['stage']==0:p.ge(i,value=max(inst['orders'][o]['release'] for o in t['orders']))
   else:
    prev=next(j for j,a in enumerate(tasks) if a['product']==t['product'] and a['batch']==t['batch'] and a['stage']==t['stage']-1)
    p.ge(i,prev,self.durations[prev])
  for machine in {t['machine'] for t in tasks}:
   seq=sorted([i for i,t in enumerate(tasks) if t['machine']==machine],key=lambda i:tasks[i]['start'])
   for a,b in zip(seq,seq[1:]):p.ge(b,a,self.durations[a])
  for j,l in enumerate(inst['lines']):
   o=l['order'];p.constraint(p.S[L+o]-p.S[j],lo=p.c[j]);p.constraint(p.S[j],hi=inst['horizon']-p.c[j])
  times=np.r_[anchor['production']['inbound'],anchor['delivery']['pickup']]
  self.event_order=sorted(range(m),key=lambda j:(round(times[j],7),0 if j>=L else 1,j))
  level=peak=0
  for j in self.event_order:
   level+=inst['lines'][j]['quantity'] if j<L else -sum(inst['orders'][j-L]['quantities'].values());peak=max(peak,level)
  if peak>inst['warehouse_capacity']:raise ValueError('anchor event order capacity')
  for a,b in zip(self.event_order,self.event_order[1:]):p.constraint(p.S[b]-p.S[a],lo=p.c[a]-p.c[b])
  h=inst['storage_cost_per_line_hour']/self.C
  for j,l in enumerate(inst['lines']):p.q+=h*(p.S[L+l['order']]-p.S[j]);p.constant-=h*p.c[j]
  p.constant+=anchor['production']['base_cost']/self.C;p.last=np.r_[[t['start'] for t in tasks],anchor['delivery']['pickup']];p.finalize();self.p=p
  trips=anchor['delivery']['trips'];self.trips=trips;nd=len(trips);d=LocalQP(L+nd+N,m);self.order_trip={o:k for k,tr in enumerate(trips) for o in tr['orders']}
  self.offsets=np.zeros(N);self.tripdur=[]
  for j in range(L):d.S[j,j]=1
  for k,tr in enumerate(trips):
   vehicle=next(v for v in inst['vehicles'] if v['id']==tr['vehicle']);previous=-1;elapsed=0
   for o in tr['orders']:
    elapsed+=distance(inst,previous,o)/vehicle['speed'];self.offsets[o]=elapsed;d.S[L+o,L+k]=1;previous=o
   elapsed+=distance(inst,previous,-1)/vehicle['speed'];self.tripdur.append(elapsed)
  for j in range(d.n):d.constraint(np.eye(d.n)[j],lo=0,hi=inst['horizon'] if j<L+nd else np.inf)
  for j,l in enumerate(inst['lines']):d.ge(L+self.order_trip[l['order']],j)
  for v in {tr['vehicle'] for tr in trips}:
   seq=sorted([k for k,tr in enumerate(trips) if tr['vehicle']==v],key=lambda k:trips[k]['departure'])
   for a,b in zip(seq,seq[1:]):d.ge(L+b,L+a,self.tripdur[a])
  for o,order in enumerate(inst['orders']):
   d.ge(L+nd+o,L+self.order_trip[o],self.offsets[o]-order['due'])
   d.q[L+nd+o]=order['penalty_per_unit_hour']*sum(order['quantities'].values())/self.C
  d.constant=(anchor['delivery']['rental_cost']+anchor['delivery']['distance_cost'])/self.C
  d.last=np.r_[anchor['production']['inbound'],[tr['departure'] for tr in trips],[max(0,anchor['delivery']['arrivals'][o]-order['due']) for o,order in enumerate(inst['orders'])]];d.finalize();self.d=d
  self.initial_interface=times/self.T
  assert self.max_violation(p,p.last)<1e-6 and self.max_violation(d,d.last)<1e-6
 def max_violation(self,q,x):return max(0,float(np.max(q.lo-q.A@x)),float(np.max(q.A@x-q.hi)))
 def exact_reference(self):
  n1,n2=self.p.n,self.d.n;A=sparse.block_diag([self.p.A,self.d.A]).toarray();lo=np.r_[self.p.lo,self.d.lo];hi=np.r_[self.p.hi,self.d.hi]
  upper=np.isfinite(hi);lower=np.isfinite(lo)
  res=linprog(np.r_[self.p.q,self.d.q],A_ub=np.r_[A[upper],-A[lower]],b_ub=np.r_[hi[upper],-lo[lower]],A_eq=np.c_[self.p.S,-self.d.S],b_eq=self.d.c-self.p.c,bounds=[(None,None)]*(n1+n2),method='highs')
  if not res.success:raise RuntimeError('reference LP failed '+res.message)
  return {'cost':float((res.fun+self.p.constant+self.d.constant)*self.C),'status':res.message,'scope':'optimal only for this fixed batch-route-inventory-event structure'}
 def replay(self,presult,dresult):
  inst=self.inst;L=self.L;N=self.N;a=presult['response'][:L];ready=order_ready(inst,a)

  deps=[];arr=np.zeros(N);pickup=np.zeros(N);fleet={};trips=[]
  for k,tr in enumerate(self.trips):
   dep=max(float(dresult['x'][L+k]),float(max(ready[o] for o in tr['orders'])),fleet.get(tr['vehicle'],0))
   fleet[tr['vehicle']]=dep+self.tripdur[k];deps.append(dep);new=deepcopy(tr);new.update(departure=dep,return_time=dep+self.tripdur[k],kit_ready=float(max(ready[o] for o in tr['orders'])));new.pop('return',None);trips.append(new)
   for o in tr['orders']:pickup[o]=dep;arr[o]=dep+self.offsets[o]

  stock=inventory(inst,np.round(a,6),np.round(pickup,6));issues=stock['issues'][:]
  tasks=deepcopy(self.tasks)
  for j,t in enumerate(tasks):t['start']=float(presult['x'][j]);t['end']=float(presult['x'][j]+self.durations[j])
  if float(np.max(pickup))>inst['horizon']+1e-5:issues.append('departure_horizon')
  if self.max_violation(self.p,presult['x'])>1e-5:issues.append('production_QP_constraints')
  if self.max_violation(self.d,dresult['x'])>1e-5:issues.append('delivery_QP_constraints')
  penalty=sum(o['penalty_per_unit_hour']*sum(o['quantities'].values())*max(0,arr[k]-o['due']) for k,o in enumerate(inst['orders']))
  base=self.anchor['production']['base_cost'];deliverybase=self.anchor['delivery']['rental_cost']+self.anchor['delivery']['distance_cost']
  storage=inst['storage_cost_per_line_hour']*sum(max(0,pickup[l['order']]-a[j]) for j,l in enumerate(inst['lines']))
  return {'type':'fixed_structure_retimed','feasible':not issues,'issues':issues,'cost':float(base+deliverybase+penalty+storage),'production_base_cost':base,'storage_cost':float(storage),'delivery_base_cost':deliverybase,'tardiness_cost':float(penalty),'warehouse':stock,'tasks':tasks,'trips':trips,'inbound':a.tolist(),'pickup':pickup.tolist(),'arrivals':arr.tolist(),'replay_change_hours':float(np.max(np.abs(pickup-dresult['response'][L:])))}
