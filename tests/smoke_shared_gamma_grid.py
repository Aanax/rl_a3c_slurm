# Run only on kiae in goarl_old from the first reviewed snapshot.
import hashlib,json,subprocess,pathlib,configparser
parent=pathlib.Path("/s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs")
base=parent/"oracle_shared_future_intrinsic_concat_1worker_restoration_0_20261003_retry1"
variants=[["0p9","0","c6769097d809a0ea727dd5e2d3b74f95c5d554825f62ce2388eec424f9c67573","b8d567f419f8036ee3f9a0d871493bfea2b8a6e69646db6c2b443820f7327cba","cb18a705cfcb32426caaf4676866e55023c666435aced32d6a7e94953a52ac84"],["0p9","0p9","343d9e37a33f311ad35a88519373baca658824d3d8fa38949171903465cde88d","a451c0198f079b8fbe8be5fbb378a462ef5f8b608001d9157d65193605acb85f","48e0d346993b27b426ba9aa5994ad8919a4737e0a057df84ff464ebc232b3bc2"],["0p9375","0","0b6b02274fbc49884dbdffe655f729a39c7d8d71ffce4db750a595db032ca5f0","ae178477bc037b0070ddecb7d511e0e937e4b086e410735458bf18ef2923d1c6","168f65fec7d57bab292a93271b5023a3bd29312f7935d9102bf19aa39b42bd76"],["0p9375","0p9","17bc363767c2329b5593051cb700a3e767e0b6954920436f849911f2c2645fe6","012557005ca1e02d93ee1ab595c878fb0afbd4bcbf0dd6a84063c47534a3d0a0","0a1e1647115b60dcefe78e6507ebba34a8b8fcad88d3157962d4da7c9207916d"]]
expected_sources=list((base/'src').glob('*.py'))
assert len(expected_sources)==17
for g,r,ch,ph,rh in variants:
    token="oracle_shared_future_intrinsic_shared_1worker_gamma_"+g+"_restoration_"+r+"_20261010"
    root=parent/token
    for rel,expected in [("configs/run_config_"+token+".ini",ch),("slurm_scripts/our/parallel_"+token+".sh",ph),("slurm_scripts/our/run_one_run_"+token+".sh",rh)]:
        path=root/rel
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,str(path)
        if rel.endswith(".sh"):
            subprocess.run(["bash","-n",str(path)],check=True)
    assert set(p.name for p in (root/'src').glob('*.py'))==set(p.name for p in expected_sources)
    for source in expected_sources:
        assert (root/"src"/source.name).read_bytes()==source.read_bytes(),str(root/"src"/source.name)
    assert not (root/"run_workdirs").exists()
    assert not (root/("run_ids_"+token+".txt")).exists()
    assert not pathlib.Path("/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs",token).exists()
    p=root/("slurm_scripts/our/parallel_"+token+".sh")
    q=root/("slurm_scripts/our/run_one_run_"+token+".sh")
    for invalid in ["0","11","bad"]:
        assert subprocess.run(["bash",str(p),invalid],stdout=subprocess.PIPE,stderr=subprocess.PIPE).returncode!=0
        assert subprocess.run(["bash",str(q),str(root),invalid],stdout=subprocess.PIPE,stderr=subprocess.PIPE).returncode!=0
    assert not (root/"run_workdirs").exists()
    assert not (root/("run_ids_"+token+".txt")).exists()
    assert not pathlib.Path("/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs",token).exists()
    print("HASH_SOURCE_SYNTAX_INVALID_CLI_PASS",token,flush=True)
first=parent/("oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010")
extra={"plot_trainings_oracle_result.ipynb":"2376cb0a6c1eb2c022f276d1d8d206dd61cb701573081d3adab89cefba7b4ce6","graphics_utils/plot_utils.py":"72874583791f25474a4a25fdf0c5388cbafd0eb63f56aaece531420b508c061c","tests/test_plot_utils.py":"c52e95d65a55aa1bc9c8f49d3444d8313698f1e83bfadb060f354ea41f567093","tests/test_shared_future_delta_oracle.py":"88b3c09f574a0d80ca158d659c6f0f081e9d017ff3420a42b7aee44c12410903","docs/experiments/20261010-shared-gamma-grid.md":"c26d7f346ddb72203680edf85a46081d13bfe9fb04c1d645a36785cdb7c37a22","docs/experiments/20261010-shared-gamma-grid-budget.md":"8ff37426bc4f8c7140f10a4ed4a10da9678da58224b7dc7a0268bbdd85f0d9fb"}
for rel,expected in extra.items():
    assert hashlib.sha256((first/rel).read_bytes()).hexdigest()==expected,rel
nb=json.loads((first/"plot_trainings_oracle_result.ipynb").read_text())
assert nb["cells"][-2]["id"]=="shared-gamma-grid-note"
assert nb["cells"][-1]["id"]=="shared-gamma-grid-plot"
source="".join(nb["cells"][-1]["source"])
assert hashlib.sha256(source.encode()).hexdigest()=="50051f9c4f0967b3708da177a46c92ab8f9dd33a55fe93418aa9ed18041a160b"
compile(source,"grid-cell","exec")
try:
    import nbformat
except ImportError:
    print("NBFORMAT_UNAVAILABLE",flush=True)
else:
    nbformat.validate(nb)
    print("NBFORMAT_PASS",flush=True)
print("ALL_DEPLOYMENT_CHECKS_PASS",flush=True)

import sys,runpy,pathlib,types,torch
parent=pathlib.Path("/s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs")
first=parent/"oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010"
sys.path.insert(0,str(first/"src"))
import model
torch.set_num_threads(1)
for g in ["0p9","0p9375"]:
    for r in ["0","0p9"]:
        token="oracle_shared_future_intrinsic_shared_1worker_gamma_"+g+"_restoration_"+r+"_20261010"
        root=parent/token
        main=root/"src/main.py"
        sys.argv=[str(main),str(root/("configs/run_config_"+token+".ini")),"1"]
        args=runpy.run_path(str(main),run_name="grid_preflight")["args"]
        assert args.gamma==float(g.replace("p",".")) and args.gamma_restoration==float(r.replace("p","."))
        assert args.actor_input_mode==args.critic_input_mode=="shared"
        assert args.seed==1 and args.workers==1 and args.total_steps_stop==15000000
        net=getattr(model,args.model_type)(4,types.SimpleNamespace(n=6),args)
        assert sum(isinstance(m,type(net.shared_encoder)) for m in net.modules())==1
        assert net.actor_linear.in_features==net.critic_linear.in_features==net.critic_linear_intrinsic.in_features==1024
        assert net.shared_future_delta_head.in_channels==64
        with torch.no_grad():
            output=net(torch.randn(2,4,80,80),None,None)
        assert len(output)==7
        for i,shape in [(0,(2,1)),(1,(2,6)),(4,(2,64,4,4)),(5,(2,1)),(6,(2,64,4,4))]:
            assert tuple(output[i].shape)==shape
            assert torch.isfinite(output[i]).all()
        assert not output[6].requires_grad
        print("REAL_PARSER_ONE_SHARED_ENCODER_ALL_HEADS_FORWARD_PASS",token,flush=True)
print("ALL_FOUR_MODEL_CHECKS_PASS",flush=True)

print('PLOT_IMPORT_START',flush=True)
import os,io,contextlib,tempfile,shutil
import faulthandler
faulthandler.dump_traceback_later(30,repeat=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from unittest.mock import patch
sys.path.insert(0,str(first))
from graphics_utils.plot_utils import get_log_df,get_mean_interpolated_stats_df,draw_mean_with_std
print('PLOT_IMPORT_DONE',flush=True)

def run_plot_case(log_root, mutate=False):
    namespace={"os":os,"plt":plt,"np":np,"pd":pd,"get_log_df":get_log_df,
               "get_mean_interpolated_stats_df":get_mean_interpolated_stats_df,
               "draw_mean_with_std":draw_mean_with_std}
    print('PLOT_CASE_EXEC_START',flush=True)
    for index in [2,4]:
        exec("".join(nb["cells"][index]["source"]),namespace)
    code=source.replace("/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs",str(log_root))
    plt.close("all")
    output=io.StringIO()
    original_copy=shutil.copyfile
    def copy_then_mutate(src,dst,*args,**kwargs):
        result=original_copy(src,dst,*args,**kwargs)
        pathlib.Path(src).write_text(make_rows(999.0,0))
        return result
    manager=patch("shutil.copyfile",side_effect=copy_then_mutate) if mutate else contextlib.nullcontext()
    print('PLOT_CASE_EXEC_CELL',flush=True)
    with manager,contextlib.redirect_stdout(output):
        exec(compile(code,"shared-grid-notebook-cell","exec"),namespace)
    return namespace,output.getvalue()

def make_rows(reward,offset,count=35,step=100000,nan_row=None):
    lines=[]
    for i in range(1,count+1):
        value="nan" if i==nan_row else str(reward)
        lines.append("2026-10-10 00:00:00,000 : Time 00h 00m 00s, episode reward "+value+
                     ", episode length 100, reward mean "+value+", frames "+str(offset+i*step)+"\n")
    return "".join(lines)

with tempfile.TemporaryDirectory() as temporary:
    log_root=pathlib.Path(temporary)
    namespace,text=run_plot_case(log_root)
    assert not namespace["grid_curves"] and not plt.get_fignums()
    assert "No eligible results" in text
    print("NOTEBOOK_MISSING_DIRECTORIES_PASS",flush=True)
    tokens=[item[0] for item in namespace["grid_variants"]]
    for index,token in enumerate(tokens):
        folder=log_root/token
        folder.mkdir()
        (folder/"PongNoFrameskip-v4_log_1").write_text(make_rows(index+1,index*50000))
        if index==0:
            (folder/"PongNoFrameskip-v4_log_2").write_text("")
            (folder/"PongNoFrameskip-v4_log_3").write_text("Time\n")
            (folder/"PongNoFrameskip-v4_log_4").write_text(make_rows(1,0,count=1,step=3000000))
            (folder/"PongNoFrameskip-v4_log_5").write_text(make_rows(1,0,step=1000))
            (folder/"PongNoFrameskip-v4_log_6").write_text(make_rows(1,0,nan_row=15))
    namespace,text=run_plot_case(log_root)
    assert len(namespace["grid_curves"])==4
    assert all(item[1]==1 for item in namespace["grid_curves"])
    assert "nonfinite rolling reward after first nine warmup rows" in text
    assert "under cutoff" in text and "unreadable or malformed log" in text
    assert len(namespace["ax"].lines)==4
    for index,line in enumerate(namespace["ax"].lines):
        x=np.asarray(line.get_xdata())
        y=np.asarray(line.get_ydata())
        assert np.isfinite(y).all() and np.allclose(y,index+1)
        assert x.min()>=namespace["lower"] and x.max()<=namespace["upper"] and x.max()>2000000
    print("NOTEBOOK_EMPTY_HEADER_SINGLE_ROW_UNDER_CUTOFF_NAN_COMMON_SUPPORT_PASS",flush=True)
    for token in tokens:
        for item in (log_root/token).iterdir():
            item.unlink()
    for index,token in enumerate(tokens):
        (log_root/token/"PongNoFrameskip-v4_log_1").write_text(make_rows(index+1,index*50000))
    namespace,text=run_plot_case(log_root,mutate=True)
    for index,line in enumerate(namespace["ax"].lines):
        assert np.allclose(line.get_ydata(),index+1)
    assert all("999.0" in (log_root/token/"PongNoFrameskip-v4_log_1").read_text() for token in tokens)
    print("NOTEBOOK_FROZEN_COPIES_AFTER_SOURCE_MUTATION_PASS",flush=True)
    for token in tokens:
        for item in (log_root/token).iterdir():
            item.unlink()
    namespace,text=run_plot_case(log_root)
    assert not namespace['grid_curves'] and not plt.get_fignums()
    print('NOTEBOOK_EXISTING_ZERO_ELIGIBLE_PASS',flush=True)
    for index,token in enumerate(tokens[:2]):
        (log_root/token/"PongNoFrameskip-v4_log_1").write_text(make_rows(index+1,2000000+index*3000000,count=11))
    namespace,text=run_plot_case(log_root)
    assert len(namespace['grid_curves'])==2 and not plt.get_fignums()
    assert 'No common observed support' in text
    print('NOTEBOOK_DISJOINT_SUPPORT_PASS',flush=True)
faulthandler.cancel_dump_traceback_later()
print("SHARED_GAMMA_GRID_PREFLIGHT_PASS",flush=True)
