"""One supervisor: three authorized arms, serial GPU reservations, no secrets.

Each arm has its own writable mount. Any failed preflight stops further work;
no historical container or unrelated process is stopped or resumed.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/choice_dpp_request_fit_v4_score1200_crn'
PREFIX='jev-request-fit-v4-'
TEMPS=[1.,1.5,2.]
STAGES=['routing-audit','adapt','preflight','run','analyze','audit']


def read(p):return json.loads(p.read_text())
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def docker(*args):return subprocess.check_output(['docker',*args],text=True,timeout=90).strip()
def inspect(name):
    return json.loads(docker('inspect',name))[0] if docker('ps','-a','--filter','name=^/'+name+'$','--format','{{.ID}}') else None
def tag(t):return {1.:'10',1.5:'15',2.:'20'}[t]
def armroot(t):return ROOT/('reports/choice_dpp_request_fit_v4_t'+tag(t)+'_1200_crn')
def method(t):return 'jev_choice_dpp_request_fit_v4_softmax_t'+tag(t)+'_crn'
def stopped():return (OUT/'stop_requested.json').exists() or any((armroot(t)/'stop_requested.json').exists() for t in TEMPS)
def state(stage,**fields):save(OUT/'controller_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**fields))


def free_gpu():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    free=[int(r.split(',')[0]) for r in rows.splitlines() if int(r.split(',')[1])<256 and int(r.split(',')[2])==0]
    ids=docker('ps','-q').split()
    for info in json.loads(docker('inspect',*ids)) if ids else []:
        for req in info['HostConfig'].get('DeviceRequests') or []:
            if req.get('Count')==-1:return None
            free=[g for g in free if str(g) not in (req.get('DeviceIDs') or [])]
    return next((g for g in [0,1,2] if g in free),None)


def launch(stage,t=None):
    root=OUT if t is None else armroot(t)
    name=PREFIX+('compare' if t is None else 't'+tag(t)+'-'+stage)
    gpu=stage in ['adapt','preflight','run'];device=free_gpu() if gpu else None
    if gpu and device is None:return None
    p=read(root/'protocol.json') if t is not None else read(armroot(1.)/'protocol.json')
    args=['run','-d','--name',name,'--network','none','--shm-size','2g','--user',f'{os.getuid()}:{os.getgid()}',
        '-e','PYTHONUNBUFFERED=1','-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/tmp/hf','-e','TRANSFORMERS_OFFLINE=1',
        '-e','OMP_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=2','-e','MKL_NUM_THREADS=2',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=','-e','MPLCONFIGDIR=/tmp/mpl',
        '-v',f'{ROOT}:/workspace:ro','-v',f'{root}:/workspace/reports/{root.name}:rw','-w','/workspace','--entrypoint','python']
    if gpu:args+=['--gpus','device='+str(device),'-e','JEV_PHYSICAL_GPU='+str(device)]
    if t is None:command=['/workspace/scripts/compare_jev_request_fit_v4_temperatures1200.py']
    elif stage in ['routing-audit','audit']:
        command=['/workspace/scripts/audit_jev_request_fit_v4_temperatures1200.py','--temperature',str(t)]
        if stage=='audit':command+=['--final']
    else:command=['/workspace/scripts/run_jev_request_fit_v4_temperatures1200.py',stage,'--temperature',str(t)]
    cid=docker(*args,p['inference_image'] if gpu else p['analysis_image'],*command)
    jobs=read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
    jobs[name]=dict(container_id=cid,name=name,stage=stage,temperature=t,physical_gpu=device,started_unix=time.time())
    save(OUT/'jobs.json',jobs);return inspect(name)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    if args.launch:
        assert (OUT/'score_protocol.json').exists() and not stopped()
        if (OUT/'launch.json').exists():
            old=read(OUT/'launch.json')['pid']
            try:os.kill(old,0)
            except ProcessLookupError:pass
            else:raise RuntimeError('Existing supervisor is still alive')
        env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ['TOKEN','SECRET','API_KEY'])}
        with (OUT/'controller.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve())],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True)
        save(OUT/'launch.json',dict(pid=proc.pid,started_unix=time.time()));print('LAUNCHED',proc.pid);return
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        while not (OUT/'host_score_passed.json').exists():
            if stopped():raise RuntimeError('Own stop requested')
            if (OUT/'api_terminal.json').exists() and not read(OUT/'api_terminal.json')['passed']:
                raise RuntimeError('API/preflight failed; no full generation started')
            state('waiting_for_real_score_preflight_and_full_cache');time.sleep(15)
        assert read(OUT/'host_score_passed.json')['passed'] and read(OUT/'api_smoke_passed.json')['passed']
        for t in TEMPS:
            subprocess.check_call([sys.executable,str(ROOT/'scripts/run_jev_request_fit_v4_temperatures1200.py'),
                                   'prepare','--temperature',str(t)],cwd=ROOT)
        complete=False
        while not complete:
            if stopped():raise RuntimeError('Own stop requested')
            complete=True;progress={}
            # GPU launch and reservation are serial in this loop, preventing
            # two arms from racing for the same physically idle device.
            for t in TEMPS:
                for stage in STAGES:
                    name=PREFIX+'t'+tag(t)+'-'+stage;info=inspect(name)
                    if info is None:info=launch(stage,t)
                    if info is None:
                        complete=False;progress[str(t)]=dict(stage='waiting_for_gpu',next_stage=stage);break
                    if info['State']['Running']:
                        complete=False;path=armroot(t)/method(t)/'status.json'
                        progress[str(t)]=dict(stage=stage,progress=read(path) if path.exists() else {});break
                    if info['State']['ExitCode']!=0 or info['State'].get('OOMKilled'):
                        raise RuntimeError('Own stage failed: '+name)
                else:progress[str(t)]=dict(stage='complete')
            state('generation_arms',arms=progress)
            if not complete:time.sleep(15)
        while True:
            info=inspect(PREFIX+'compare') or launch('compare')
            if info['State']['Running']:state('compare');time.sleep(15);continue
            if info['State']['ExitCode']!=0:raise RuntimeError('Combined comparison failed')
            break
        assert read(OUT/'comparison/completion_audit.json')['passed']
        state('complete',formal_generations=3600,compared_records=24000,report='comparison/report.md')
    except Exception as exc:
        state('failed',error=str(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
