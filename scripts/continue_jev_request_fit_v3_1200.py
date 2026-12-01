"""Supervise only this experiment's containers; choose any idle authorized GPU."""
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
OUT=ROOT/'reports/choice_dpp_request_fit_v3_1200_crn'
PREFIX='jev-request-fit-v3-1200-'
METHOD='jev_choice_dpp_request_fit_v3_softmax_t1_crn'
SCRIPT='/workspace/scripts/run_jev_request_fit_v3_1200.py'


def read(path):return json.loads(path.read_text())
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def docker(*args):return subprocess.check_output(['docker',*args],text=True,timeout=90).strip()
def stopped():return (OUT/'stop_requested.json').exists()
def state(stage,**fields):save(OUT/'controller_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**fields))
def inspect(name):
    return json.loads(docker('inspect',name))[0] if docker('ps','-a','--filter','name=^/'+name+'$','--format','{{.ID}}') else None


def free_gpu():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    free=[int(r.split(',')[0]) for r in rows.splitlines() if int(r.split(',')[1])<256 and int(r.split(',')[2])==0]
    ids=docker('ps','-q').split()
    for info in json.loads(docker('inspect',*ids)) if ids else []:
        for req in info['HostConfig'].get('DeviceRequests') or []:
            if req.get('Count')==-1:return None
            free=[g for g in free if str(g) not in (req.get('DeviceIDs') or [])]
    return next((g for g in [0,1,2] if g in free),None)


def step(stage,gpu=False):
    name=PREFIX+stage
    while True:
        if stopped():raise RuntimeError('Own stop marker present')
        info=inspect(name)
        if info is None:
            p=read(OUT/'protocol.json');device=free_gpu() if gpu else None
            if gpu and device is None:state('waiting_for_gpu',next_stage=stage);time.sleep(15);continue
            args=['run','-d','--name',name,'--network','none','--shm-size','2g','--user',f'{os.getuid()}:{os.getgid()}',
                '-e','PYTHONUNBUFFERED=1','-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/tmp/hf','-e','TRANSFORMERS_OFFLINE=1',
                '-e','OMP_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=2','-e','MKL_NUM_THREADS=2',
                '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=','-e','MPLCONFIGDIR=/tmp/mpl',
                '-v',f'{ROOT}:/workspace:ro','-v',f'{OUT}:/workspace/reports/{OUT.name}:rw','-w','/workspace','--entrypoint','python']
            if gpu:args+=['--gpus','device='+str(device),'-e','JEV_PHYSICAL_GPU='+str(device)]
            audit_script='/workspace/scripts/audit_jev_request_fit_v3_1200.py'
            command=[audit_script,'--final'] if stage=='audit' else ([audit_script] if stage=='routing-audit' else [SCRIPT,stage])
            cid=docker(*args,p['inference_image'] if gpu else p['analysis_image'],*command)
            jobs=read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
            jobs[stage]=dict(container_id=cid,name=name,physical_gpu=device,started_unix=time.time());save(OUT/'jobs.json',jobs)
            info=inspect(name)
        if info['State']['Running']:
            progress=read(OUT/METHOD/'status.json') if (OUT/METHOD/'status.json').exists() else {}
            state(stage,container=name,progress=progress);time.sleep(15);continue
        if info['State']['ExitCode']!=0 or info['State'].get('OOMKilled'):raise RuntimeError(stage+' failed; inspect '+name)
        return


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');parser.add_argument('--adapt-only',action='store_true');a=parser.parse_args()
    if a.launch:
        assert (OUT/'protocol.json').exists() and not stopped()
        env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ['TOKEN','SECRET','API_KEY'])}
        command=[sys.executable,str(Path(__file__).resolve())]+(['--adapt-only'] if a.adapt_only else [])
        with (OUT/'controller.log').open('a') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        save(OUT/'launch.json',dict(pid=proc.pid,started_unix=time.time(),adapt_only=a.adapt_only))
        print('LAUNCHED',proc.pid);return
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        step('adapt',True)
        if a.adapt_only:state('adaptation_complete_waiting_for_score');return
        while not (OUT/'host_score_passed.json').exists():
            if stopped():raise RuntimeError('Own stop marker present')
            state('waiting_for_score');time.sleep(15)
        step('routing-audit');step('preflight',True);step('run',True);step('analyze');step('audit')
        assert read(OUT/'summary.json')['complete'] and read(OUT/'independent_completion_audit.json')['passed']
        state('complete',new_formal_generations=1200,compared_records=19200,report='comparison/report.md')
    except Exception as exc:
        state('failed',error=str(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
