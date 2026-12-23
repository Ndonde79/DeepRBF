# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Section 3.3 and the nugget test of Section 4.3: indicator variograms in the seam frame, a nested model fitted on one seam and scored on the other."""
import time, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; RES.mkdir(exist_ok=True)
import deeprbf_recovered as nat
import seam_lib as N
from scipy.optimize import least_squares
D=N.load(); vg={}
sph=lambda h:np.where(h<1,1.5*h-.5*h**3,1.)
for sm in ('West','East'):
    d=D[D.seam==sm].reset_index(drop=True); X=d[['X','Y','Z']].to_numpy(); o=d.o.to_numpy(); h=d.hole.to_numpy(); U=N.Unfold(X,o==1,h,40)(X); var=o.mean()*(1-o.mean()); hid=pd.factorize(h)[0]
    rows=[]
    # across the seam: pairs in one hole, by separation normal to the seam
    for hh in np.unique(hid):
        k=np.flatnonzero(hid==hh); a,b=np.triu_indices(len(k),1); a,b=k[a],k[b]; dz=np.abs(U[a,2]-U[b,2]); rows.append(np.c_[dz,(o[a]-o[b])**2/2])
    P=np.vstack(rows); e=np.arange(0.5,26,1.); i=np.digitize(P[:,0],e); ac=[(P[i==j,0].mean(),P[i==j,1].mean()/var,int((i==j).sum())) for j in range(1,len(e)) if (i==j).sum()>50]
    # along the seam: pairs in different holes at the same height above the seam (within 0.5 m)
    q=np.argsort(U[:,2]); s=[]; z=U[q,2]
    for n,i0 in enumerate(q):
        j=q[n+1:np.searchsorted(z,z[n]+.5,'right')]
        if len(j): j=j[hid[j]!=hid[i0]]; s.append(np.c_[np.hypot(*(U[j,:2]-U[i0,:2]).T),(o[j]-o[i0])**2/2, np.full(len(j),(U[i0,2]))])
    S=np.vstack(s); e=np.array([5,15,25,35,50,70,90,120,160,200,260,340,440]); i=np.digitize(S[:,0],e); al=[(S[i==j,0].mean(),S[i==j,1].mean()/var,int((i==j).sum())) for j in range(1,len(e)) if (i==j).sum()>50]
    vg[sm]=(np.array(ac),np.array(al)); print(sm,'ore share',round(o.mean(),3)); print(' across',[(round(a,1),round(b,2)) for a,b,c in ac][:16]); print(' along ',[(round(a),round(b,2),c) for a,b,c in al])

from scipy.linalg import cho_factor, cho_solve
fitp={}
g=lambda p,h,z:p[0]+p[1]*sph(np.sqrt((h/p[2])**2+(z/p[3])**2))+p[4]*sph(z/p[5])
for sm in vg:
    ac,al=vg[sm]; ac=ac[ac[:,0]<=20]
    f=lambda p:np.r_[(g(p,0*ac[:,0],ac[:,0])-ac[:,1]),(g(p,al[:,0],0*al[:,0])-al[:,1])]
    r=least_squares(f,[.2,.5,30,6,.25,12],bounds=([0,0,5,1,0,2],[1,1,150,20,1,40])); fitp[sm]=r.x; print(sm,dict(zip(['nugget','c_short','range_along','range_across','c_seam','range_across_seam'],r.x.round(2))),'rms',round(np.sqrt(np.mean(r.fun**2)),3),'share already lost between holes 25 m or more apart:',round((r.x[0]+r.x[1])/(r.x[[0,1,4]].sum()),2),flush=True)
def cov(p,A,B):
    s=p[[0,1,4]].sum(); H=np.hypot(A[:,None,0]-B[None,:,0],A[:,None,1]-B[None,:,1]); Z=np.abs(A[:,None,2]-B[None,:,2])
    return (p[1]*(1-sph(np.sqrt((H/p[2])**2+(Z/p[3])**2)))+p[4]*(1-sph(np.sqrt((H/3000.)**2+(Z/p[5])**2))))/s, p[0]/s
def dual(p,A,y,Q):
    K,n=cov(p,A,A); K[np.diag_indices(len(A))]+=n; c=cho_factor(K,lower=True,overwrite_a=True); a,b=cho_solve(c,y),cho_solve(c,np.ones(len(A))); mu=a.sum()/b.sum(); w=a-mu*b
    return np.concatenate([mu+cov(p,Q[i:i+1500],A)[0]@w for i in range(0,len(Q),1500)])
def ikn(p,A,y,Q,nd):
    s=p[[0,1,4]].sum(); V=nat.GSLIBVariogram(p[0]/s,[nat.GSLIBStructure('spherical',p[1]/s,p[2],p[2],p[3]),nat.GSLIBStructure('spherical',p[4]/s,3000.,3000.,p[5])]); return np.nan_to_num(np.asarray(nat.kriging_gslib(A.tolist(),y.tolist(),Q.tolist(),V,nat.SearchEllipsoid(250.,250.,30.),max_data=nd)['estimate']),nan=y.mean())
OTHER=dict(West='East',East='West'); rows=[]; t0=time.time()
for sm in ('West','East'):
    d=D[D.seam==sm].reset_index(drop=True); X=d[['X','Y','Z']].to_numpy()+np.random.default_rng(3).normal(0,.005,(len(d),3)); o=d.o.to_numpy(); h=d.hole.to_numpy().astype(str); p=fitp[OTHER[sm]]
    for seed in (0,1,2):
        fo=N.folds(h,5,seed); R={}
        for i in range(5):
            tr=fo!=i; te=~tr; U=N.Unfold(X[tr],o[tr]==1,h[tr],40); A,Q=U(X[tr]),U(X[te]); y=o[tr]
            P={'DeepRBF, nugget 0.75 (base)':N.predict(A,y,Q,240.,20.,.75,'DeepRBF'),'DeepRBF, nugget 0.30 as measured down the hole':N.predict(A,y,Q,240.,20.,.30,'DeepRBF'),
               'DeepRBF, nugget 0.2, ranges 30 and 8 m':N.predict(A,y,Q,30.,8.,.2,'DeepRBF'),'Nested variogram, kriging 24':ikn(p,A,y,Q,24),'Nested variogram, kriging 60':ikn(p,A,y,Q,60)}
            if seed==1: P['Nested variogram, all data']=dual(p,A,y,Q)
            for k,vv in P.items(): R.setdefault(k,np.zeros(len(o)))[te]=vv
        for k,vv in R.items(): rows.append(dict(seam=sm,seed=seed,model=k,F1=N.f1(o,vv>=np.quantile(vv,1-o.mean())),AUC=N.auc(o,vv),Brier=N.brier(o,vv)))
    print(sm,round(time.time()-t0),'s',flush=True)
T=pd.DataFrame(rows); T.to_csv(RES / 'nugget_test.csv',index=False)
print(T.groupby(['seam','model'],sort=False)[['F1','AUC','Brier']].mean().round(3).to_string()); print(T[T.seed==1].groupby('model',sort=False)[['F1','AUC','Brier']].mean().round(3).to_string())
