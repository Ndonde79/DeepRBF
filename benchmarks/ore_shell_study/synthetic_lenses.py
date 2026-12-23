# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Table 11: synthetic lenses.

    python synthetic_lenses.py 33.4,50 0.7,1.2 5        (hole spacings, sigmas, number of cases)"""
import sys,os,time,json,tempfile; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
a=sys.argv[1:]; sys.argv=['x']; os.environ['BENCH_OUT']=os.path.join(tempfile.gettempdir(),'bench_unused.jsonl')
import numpy as np, bench_deeprbf as b
from deeprbf.truth import _rff
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
n=b.n;M=b.M; SP=[float(x) for x in a[0].split(',')]; SG=[float(x) for x in a[1].split(',')]; SEEDS=range(int(a[2]))
def run(sp,sig,seed):
    rng=np.random.default_rng(100+seed);sh=rng.uniform(0,1,2)*sp;c=np.arange(0,400,sp);cx,cy=np.meshgrid((c+sh[0])%400,(c+sh[1])%400);cx=cx.ravel()+rng.normal(0,2,cx.size);cy=cy.ravel()+rng.normal(0,2,cy.size);zs=np.arange(1.,300,2.)
    X=np.c_[np.repeat(cx,zs.size),np.repeat(cy,zs.size),np.tile(zs,cx.size)];lab=b.truth(X);S=_rff(b.lens_frame(X),(60,60,10),rng,n=600)
    y=np.where(lab,0.0,np.log(.02))+sig*(np.sqrt(.5)*S+np.sqrt(.5)*rng.normal(size=len(X)));g=np.exp(y);o=g>=.3
    Q=rng.uniform([0,0,0],[400,400,300],(200000,3));t=b.truth(Q);R=2*sp;sc=np.array([1,1,R/8.]);Xf,Qf=b.lens_frame(X)*sc,b.lens_frame(Q)*sc
    f=lambda p:(2*(p&t).sum()/max(p.sum()+t.sum(),1), p.sum()/t.sum()); q=lambda v:f(v>np.quantile(v,1-o.mean())); r={}
    r['NN isotropic']=f(o[cKDTree(X).query(Q)[1]]); r['NN']=f(o[cKDTree(Xf).query(Qf)[1]])
    nug=1-0 if False else .4; V=n.GSLIBVariogram(nug,[n.GSLIBStructure('spherical',1-nug,R,R,R)]);SE=n.SearchEllipsoid(3*R,3*R,3*R)
    K=lambda v:np.nan_to_num(np.asarray(n.kriging_gslib(Xf.tolist(),v.tolist(),Qf.tolist(),V,SE,max_data=24)['estimate']))
    ik=K(o.astype(float));r['Indicator kriging']=q(ik);r['Indicator kriging, 0.5']=f(ik>.5); r['OK at cut-off']=f(K(np.minimum(g,np.quantile(g,.99)))>=.3)
    r['SciPy RBF (50 nbrs)']=q(RBFInterpolator(Xf,o.astype(float),neighbors=50,kernel='linear',smoothing=R*.5)(Qf))
    M.set_sparse_solver(True);m=M('spherical',R,nug/(1-nug));m.set_drift('constant');m.fit(Xf.tolist(),o.astype(float).tolist());v=np.asarray(m.predict(Qf.tolist()));r['DeepRBF']=q(v);r['DeepRBF, 0.5']=f(v>.5);m=M('spherical',R,nug/(1-nug));m.set_drift('constant');m.fit(Xf.tolist(),np.log(g).tolist());r['DeepRBF on log grade']=f(np.asarray(m.predict(Qf.tolist()))>np.log(.3));r['Kriging of log grade']=f(K(np.log(g))>np.log(.3))
    return r,o.mean(),lab.mean(),(o!=lab).mean()
for sp in SP:
    for sig in SG:
        T=[];t0=time.time();x=[]
        for s in SEEDS: r,*z=run(sp,sig,s);T.append(r);x.append(z)
        print(f'spacing {sp:g} sigma {sig}: ore {np.mean([z[0] for z in x]):.3f} lens {np.mean([z[1] for z in x]):.3f} misclassified {np.mean([z[2] for z in x]):.3f} ({time.time()-t0:.0f}s)')
        D=np.array([v['DeepRBF'][0] for v in T])
        for k in T[0]: F=np.array([v[k][0] for v in T]);d=D-F;print(f'   {k:22s} F1 {F.mean():.3f} sd {F.std(ddof=1) if len(F)>1 else 0:.3f}  volume ratio {np.mean([v[k][1] for v in T]):.2f}  DeepRBF minus this {d.mean():+.3f} se {d.std(ddof=1)/len(d)**.5 if len(d)>1 else 0:.3f}',flush=True)
