# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
import numpy as np
import pandas as pd
import pytest
import json
from deeprbf.continuous_run import GradeRule,estimator_digest,validate_grade,export_grade_blocks,bind_result


def rule(config):
    return GradeRule('Au','g/t','test host',2,.5,0.,.1,25.,estimator_digest(config))


def test_frozen_grade_run_blinds_assays_and_uses_paired_baseline(tmp_path):
    cfg={'method':'test'}
    r=rule(cfg)
    x=np.array([0.,100.,200.])
    d=pd.DataFrame(dict(source_row=[1,2,3],hole_id=['a','b','c'],X=x,Y=0.,Z=0.,
                        domain='host',support_m=1.,grade=x/100+1))
    def predict(train,target):
        assert set(target)=={'X','Y','Z','domain'}
        assert len(train)==2
        return dict(estimate=target.X.to_numpy()/100+1,supported=np.array([True]),n_holes=np.array([2]))
    rows,v=validate_grade(r,d,predictor=predict,config=cfg,ledger_path=tmp_path/'ledger.json')
    assert v['status']=='PASS' and v['mae_skill']==1 and v['relative_bias']==0
    assert rows.nearest_training_m.min()>=25
    with pytest.raises(ValueError,match='settings'):
        validate_grade(r,d,predictor=predict,config={'method':'different'},ledger_path=tmp_path/'ledger.json')


def test_export_keeps_unsupported_blank_and_refuses_unapproved_release(tmp_path):
    r=rule({'method':'test'})
    blocks=pd.DataFrame(dict(block_id=[1,2],X=[0,5],Y=0,Z=0,DX=5,DY=5,DZ=5,domain='host'))
    raw=dict(block_id=[1,2],estimate=[3.,9.],supported=[True,True],n_holes=[2,1])
    qa=dict(status='PASS',rule_sha256=r.digest())
    path=tmp_path/'blocks.csv'
    export_grade_blocks(r,blocks,raw,output=path,validation=qa)
    d=pd.read_csv(path)
    assert d.grade.iloc[0]==3 and np.isnan(d.grade.iloc[1])
    assert list(d.grade_status)==['ESTIMATED','UNSUPPORTED']
    denied=tmp_path/'release.csv'
    with pytest.raises(ValueError,match='Release blocked'):
        export_grade_blocks(r,blocks,raw,output=denied,validation=qa,release=True)
    assert not denied.exists()


def _gates():
    return dict(verified_units_and_assay_qaqc=True,reconciled_collar_survey_intervals=True,
                explicit_geological_domains_and_contacts=True,held_out_geometry_and_grade_pass=True,
                block_support_and_density_verified=True,resource_review_signed=True)


def test_grades_follow_block_ids_when_the_table_is_reversed(tmp_path):
    """Audit finding 02: reversing only the target table moved 1 and 3 g/t between a 125 and a 250 m3 block
    and both files were RELEASE_ELIGIBLE (weighted grade 2.333 -> 1.667)."""
    r=rule({'method':'test'})
    blocks=pd.DataFrame(dict(block_id=['A','B'],X=[0.,10.],Y=0.,Z=0.,DX=[5.,10.],DY=5.,DZ=5.,domain='host'))
    qa=dict(status='PASS',rule_sha256=r.digest(),ledger_sha256='0'*64)
    raw=bind_result(dict(block_id=['A','B'],estimate=[1.,3.],supported=[True,True],n_holes=[2,2]),r,qa,blocks)
    out=[]
    for k,t in enumerate((blocks,blocks.iloc[::-1])):
        p=tmp_path/f'b{k}.csv'; res=export_grade_blocks(r,t,raw,output=p,validation=qa,release_evidence=_gates(),release=True)
        assert res['mode']=='GATED_GRADE_EXPORT' and res['result_bound']
        d=pd.read_csv(p).set_index('block_id'); out.append(d)
        v=d.DX*d.DY*d.DZ; assert abs((d.grade*v).sum()/v.sum()-(1*125+3*250)/375)<1e-12
        assert json.load(open(res['manifest']))['result_sha256']
    assert out[0].grade.to_dict()==out[1].grade.to_dict()=={'A':1.,'B':3.}
    assert json.load(open(str(tmp_path/'b0.csv')+'.manifest.json'))['result_sha256']==json.load(open(str(tmp_path/'b1.csv')+'.manifest.json'))['result_sha256']


def test_unkeyed_missing_duplicate_and_stale_results_are_refused(tmp_path):
    r=rule({'method':'test'})
    blocks=pd.DataFrame(dict(block_id=[1,2,3],X=[0.,5,10],Y=0.,Z=0.,DX=5.,DY=5.,DZ=5.,domain='host'))
    qa=dict(status='PASS',rule_sha256=r.digest(),ledger_sha256='1'*64)
    base=dict(estimate=[1.,2,3],supported=[True]*3,n_holes=[2]*3)
    with pytest.raises(ValueError,match='block_id'): export_grade_blocks(r,blocks,base,output=tmp_path/'a.csv',validation=qa)
    with pytest.raises(ValueError,match='missing'): export_grade_blocks(r,blocks,dict(base,block_id=[1,2,4]),output=tmp_path/'b.csv',validation=qa)
    with pytest.raises(ValueError,match='duplicate'): export_grade_blocks(r,blocks,dict(base,block_id=[1,1,2]),output=tmp_path/'c.csv',validation=qa)
    stale=bind_result(dict(base,block_id=[1,2,3]),r,qa,blocks.assign(DX=6.))
    with pytest.raises(ValueError,match='another run'): export_grade_blocks(r,blocks,stale,output=tmp_path/'d.csv',validation=qa)
    with pytest.raises(ValueError,match='result_bound'):
        export_grade_blocks(r,blocks,dict(base,block_id=[1,2,3]),output=tmp_path/'e.csv',validation=qa,release_evidence=_gates(),release=True)
    assert not any((tmp_path/n).exists() for n in ('a.csv','b.csv','c.csv','d.csv','e.csv'))
