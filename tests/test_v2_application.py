import json
from pathlib import Path
import numpy as np
import pytest
from scipy.io import savemat,loadmat

from pystamps.workflow_settings import (GammaPrepareConfig,check_prepared,record_prepared,
    apply_stamps_parameters,check_pending_parameters,advance_pending_parameters,pending_parameter_step,
    execution_environment)
from pystamps.workflows.application import (load_project_config,select_steps,task_args,
    receipt_matches,_stat,_sha,_validate_research_argv,project_locations,
    CONTROL,DS,FUSE,STAMPS)


def test_template_defaults_and_steps(tmp_path):
    p=tmp_path/'project.yaml'; p.write_text('application:\n  workflow: stamps-sbas\n')
    raw=load_project_config(p)
    assert raw['gamma_prepare']['da_threshold']==0.60
    assert raw['runtime']['stage2_kernel_backend']=='native'
    assert select_steps('stamps-sbas',dostep='phase.unwrap')==('phase.unwrap',)
    assert select_steps('stamps-sbas',end='scatterers.merge')==STAMPS[:5]
    assert select_steps('stamps-sbas',export=False)==STAMPS[:-1]
    assert select_steps('hybrid-psds')==(CONTROL,DS,FUSE)
    assert select_steps('hybrid-psds',start=DS)==(DS,FUSE)
    with pytest.raises(ValueError): select_steps('hybrid-psds',start=FUSE,end=CONTROL)
    with pytest.raises(ValueError): select_steps('stamps-sbas',start='phase.unwrap',dostep='phase.unwrap')
    with pytest.raises(ValueError): select_steps('stamps-sbas',dostep='products.export',export=False)


@pytest.mark.parametrize('content',[
    'control:\n  method: lambda\n',
    'ds:\n  method: emi\n',
    'stamps_parameters:\n  unwrap_method: made-up\n',
    'gamma_prepare:\n  da_threshold: 0\n',
    'stamps_parameters:\n  scn_kriging_flag: "y"\ngacos:\n  enabled: true\n',
    'runtime_tuning:\n  grid_memory_fraction: 1.0\n',
    'paths:\n  typo_path: abc\n',
    'application:\n  workflow: stamps-sbas\n  workflow: hybrid-psds\n',
])
def test_invalid_config(tmp_path,content):
    p=tmp_path/'project.yaml';p.write_text(content)
    with pytest.raises((ValueError,TypeError)):load_project_config(p)


def test_gamma_preparation_signature(tmp_path):
    default=GammaPrepareConfig()
    custom=GammaPrepareConfig(da_threshold=.45)
    check_prepared(tmp_path,default)
    with pytest.raises(ValueError,match='no preparation signature'):check_prepared(tmp_path,custom)
    record_prepared(tmp_path,custom)
    check_prepared(tmp_path,custom)
    with pytest.raises(ValueError,match='changed'):check_prepared(tmp_path,default)


def test_scalar_parameters_and_pending(tmp_path):
    p=tmp_path/'parms.mat'
    savemat(p,{'unwrap_method':'3D_QUICK','scn_kriging_flag':'n','unused':np.arange(6).reshape(2,3)})
    old=p.read_bytes()
    with pytest.raises(ValueError,match='start-step'):apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},7)
    assert p.read_bytes()==old and pending_parameter_step(tmp_path) is None
    assert apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},6,dry_run=True)=={'unwrap_method':'3D'}
    assert p.read_bytes()==old
    assert apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},6)=={'unwrap_method':'3D'}
    assert loadmat(p)['unwrap_method'][0]=='3D'
    np.testing.assert_array_equal(loadmat(p)['unused'],np.arange(6).reshape(2,3))
    assert pending_parameter_step(tmp_path)==6
    assert len(list((tmp_path/'.pystamps-config-backups').glob('*.mat')))==1
    assert apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},6)=={}
    check_pending_parameters(tmp_path,6,6)
    with pytest.raises(ValueError,match='step 6'):check_pending_parameters(tmp_path,8,8)
    advance_pending_parameters(tmp_path,6,6)
    assert pending_parameter_step(tmp_path)==7
    with pytest.raises(ValueError,match='step 7'):check_pending_parameters(tmp_path,9,9)
    advance_pending_parameters(tmp_path,7,8)
    assert pending_parameter_step(tmp_path) is None


def test_scn_incompatibility_and_execution_knobs(tmp_path):
    with pytest.raises(ValueError,match='kriging'):apply_stamps_parameters(tmp_path,{'scn_kriging_flag':'y'},7,gacos_enabled=True)
    assert execution_environment({'snaphu_workers':'auto','scn_graph_solver':'amg','grid_ifg_batch':4,'sb_invert_chunk':None})=={
        'PYSTAMPS_STAGE6_SNAPHU_WORKERS':'auto','PYSTAMPS_SCN_KRIG_GRAPH_SOLVER':'amg','PYSTAMPS_STAGE6_GRID_IFG_BATCH':'4'}


def test_actual_adaptive_cli_args(tmp_path):
    p=tmp_path/'project.yaml'
    p.write_text('''application: {workflow: hybrid-psds}
paths: {work_dir: work, data_dir: ../gamma}
control: {method: huber, input: control.npz, cell_m: 1000, reference_point_id: 0, reference_epoch: 0, min_coherence: 0.75}
ds: {input: ds.npz, phase_aligned: true, max_ks: 0.2, reference_epoch: 0, backend: native}
hybrid: {input: hybrid.npz, same_geometry: true, xy_crs: 'EPSG:32650', phase_sign: -1, max_anchor_distance_m: 5000, max_control_mismatch_rad: 0.3, max_anchor_spread_rad: 0.6, min_dominant_fraction: 0.3, min_model_score: 0.8}
''')
    raw=load_project_config(p); base,work,data=project_locations(raw,p)
    assert work==tmp_path/'work' and data==tmp_path/'gamma'
    for task in (CONTROL,DS,FUSE):
        argv,inputs,out=task_args(raw,task,base,work,data)
        _validate_research_argv(argv)
        assert argv[0] in ('control-estimate','ds-link','hybrid-fuse')
        assert out.parent==work/'research'
        if task==CONTROL: assert argv[argv.index('--parameter-method')+1]=='huber'
        if task==FUSE: assert len(inputs)==3 and inputs[1]==work/'research/control.h5'
    raw['ds']['phase_aligned']=False
    with pytest.raises(ValueError,match='explicitly'):task_args(raw,DS,base,work,data)


def test_receipt_not_reused_after_input_or_output_change(tmp_path):
    p=tmp_path/'product.h5';p.write_bytes(b'old')
    inp=tmp_path/'input.npz';inp.write_bytes(b'input')
    sig=_sha(_stat(inp)); record={'status':'completed','signature':sig,'output':_stat(p)}
    assert receipt_matches(record,sig,p)
    inp.write_bytes(b'new input')
    assert not receipt_matches(record,_sha(_stat(inp)),p)
    p.write_bytes(b'new product')
    assert not receipt_matches(record,sig,p)


def test_research_dependency_receipts_and_explicit_rerun(tmp_path,monkeypatch):
    # Run the real orchestrator with fake immutable source metadata and an
    # isolated command executor; scientific kernels have their own tests.
    from types import SimpleNamespace
    from pystamps.workflows import application as app
    from pystamps import project_paths
    import pystamps.io.gamma as gamma
    cfg=tmp_path/'project.yaml'
    cfg.write_text('''application: {workflow: hybrid-psds}
paths: {work_dir: work, data_dir: ../gamma}
control: {input: c.npz, cell_m: 1000, reference_point_id: 0, reference_epoch: 0, min_coherence: 0.8}
ds: {input: d.npz, phase_aligned: true, max_ks: 0.2, reference_epoch: 0}
hybrid: {input: h.npz, same_geometry: true, xy_crs: 'EPSG:32650', phase_sign: -1, max_anchor_distance_m: 5000, max_control_mismatch_rad: 0.3, max_anchor_spread_rad: 0.6, min_dominant_fraction: 0.3, min_model_score: 0.8}
''')
    for x in ('c.npz','d.npz','h.npz','tab','itab'):
        (tmp_path/x).write_bytes(x.encode())
    project=SimpleNamespace(source=SimpleNamespace(rslc_tab=tmp_path/'tab',itab=tmp_path/'itab',acquisitions=(),interferograms=()))
    monkeypatch.setattr(project_paths,'resolve_project_paths',lambda **kw:None)
    monkeypatch.setattr(project_paths,'export_project_paths',lambda p:None)
    monkeypatch.setattr(gamma,'import_gamma_project',lambda p:project)
    monkeypatch.setattr(app,'_software_signature',lambda:'same-code')
    executed=[]
    def run(argv,cwd,env=None):
        executed.append(argv[3]);out=Path(argv[argv.index('--output')+1]);out.write_bytes(argv[3].encode())
    monkeypatch.setattr(app,'_run',run)
    raw=load_project_config(cfg);base,work,data=project_locations(raw,cfg)
    with pytest.raises(RuntimeError,match='requires current'):
        app._research(raw,(FUSE,),base,work,data,cfg,rerun=False)
    app._research(raw,(CONTROL,DS,FUSE),base,work,data,cfg,rerun=False)
    assert executed==['control-estimate','ds-link','hybrid-fuse']
    app._research(raw,(CONTROL,DS,FUSE),base,work,data,cfg,rerun=False)
    assert len(executed)==3
    raw['control']['min_coherence']=.85
    with pytest.raises(RuntimeError,match='requires current'):
        app._research(raw,(FUSE,),base,work,data,cfg,rerun=False)
    with pytest.raises(RuntimeError,match='stale or unmanaged'):
        app._research(raw,(CONTROL,),base,work,data,cfg,rerun=False)
    app._research(raw,(CONTROL,),base,work,data,cfg,rerun=True)
    assert len(list((work/'research').glob('control.h5.bak.*')))==1
    app._research(raw,(FUSE,),base,work,data,cfg,rerun=True)
    assert executed[-2:]==['control-estimate','hybrid-fuse']
    assert len(list((work/'research').glob('hybrid.h5.bak.*')))==1
    assert not (work/'.pystamps-app/lock').exists()
