"""GPU1 sequential five-method supervisor; owns only its own containers."""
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
OUT=ROOT/'reports/jev_choice_mixture1200'
PREFIX='jev-choice-mixture1200-gpu1-'
SCRIPT='/workspace/scripts/run_jev_choice_mixture1200.py'


def read(p):return json.loads(p.read_text())
def save(p,v):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def docker(*args):return subprocess.check_output(['docker',*args],text=True,timeout=90).strip()
def inspect(name):
    found=docker('ps','-a','--filter','name=^/'+name+'$','--format','{{.ID}}')
    return json.loads(docker('inspect',name))[0] if found else None
def state(stage,**kw):save(OUT/'controller_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw))
def stopped():return (OUT/'stop_requested.json').exists()


def gpu_free():
    values=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    available=False
    for line in values.splitlines():
        index,mem,util=map(int,line.split(','))
        if index==1:available=mem<256 and util==0
    if not available:return False
    ids=docker('ps','-q').split()
    if ids:
        for info in json.loads(docker('inspect',*ids)):
            for req in info['HostConfig'].get('DeviceRequests') or []:
                if req.get('Count')==-1 or '1' in (req.get('DeviceIDs') or []):return False
    return True


def start(name,args,gpu=False,analysis=False):
    p=read(OUT/'protocol.json')
    command=['run','-d','--name',name,'--network','none','--shm-size','2g',
        '--user',f'{os.getuid()}:{os.getgid()}','-e','PYTHONUNBUFFERED=1',
        '-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/tmp/hf','-e','TRANSFORMERS_OFFLINE=1',
        '-e','OMP_NUM_THREADS=2','-e','MKL_NUM_THREADS=2','-e','MPLCONFIGDIR=/tmp/mpl',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=',
        '-v',f'{ROOT}:/workspace:ro','-v',f'{OUT}:/workspace/reports/jev_choice_mixture1200:rw',
        '-w','/workspace','--entrypoint','python']
    if gpu:command+=['--gpus','device=1','--restart','on-failure:2']
    image=p['analysis_image'] if analysis else p['inference_image']
    cid=docker(*command,image,SCRIPT,*args)
    jobs=read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
    jobs[name]=dict(container_id=cid,args=args,gpu=1 if gpu else None,started_unix=time.time())
    save(OUT/'jobs.json',jobs)


def step(label,args,gpu=False,analysis=False):
    name=PREFIX+label
    first_exit_seen=None
    while True:
        if stopped():raise RuntimeError('User stop marker present; no new worker launched')
        info=inspect(name)
        if info is None:
            if gpu and not gpu_free():state('waiting_for_gpu1',next_stage=label);time.sleep(20);continue
            start(name,args,gpu,analysis);info=inspect(name)
        if info['State']['Running'] or info['State'].get('Restarting'):
            first_exit_seen=None
            progress={}
            for method in ['base','loraretriever','logo_norm','logo_entropy','jev_choice_mixture']:
                path=OUT/method/'status.json'
                if path.exists():progress[method]=read(path)
            state(label,container=name,restarts=info['RestartCount'],progress=progress)
            time.sleep(20);continue
        if gpu and info['State']['ExitCode']!=0 and info['RestartCount']<2:
            # Docker may briefly report exited before its restart timer begins.
            first_exit_seen=first_exit_seen or time.monotonic()
            if time.monotonic()-first_exit_seen<40:
                state(label,container=name,restart_pending=True,restarts=info['RestartCount'])
                time.sleep(5);continue
        assert info['State']['ExitCode']==0,label+' failed; inspect own container logs'
        assert not info['State'].get('OOMKilled'),label+' OOM'
        return


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    if args.launch:
        assert (OUT/'protocol.json').exists() and not stopped()
        env={k:v for k,v in os.environ.items() if not any(t in k.upper() for t in ['TOKEN','SECRET','API_KEY'])}
        with (OUT/'controller.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve())],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        save(OUT/'launch.json',dict(pid=proc.pid,physical_gpu=1,started_unix=time.time()))
        print('LAUNCHED GPU1 SUPERVISOR',proc.pid,flush=True);return
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        step('assets',['assets'])
        step('smoke-encoding',['smoke_encode'],gpu=True)
        step('preflight',['preflight'],gpu=True)
        step('base',['run','--method','base'],gpu=True)
        step('encoding',['encode'],gpu=True)
        for method in ['loraretriever','logo_norm','logo_entropy','jev_choice_mixture']:
            step(method,['run','--method',method],gpu=True)
        step('analysis',['analyze'],analysis=True)
        assert read(OUT/'completion_audit.json')['passed'] and read(OUT/'summary.json')['complete']
        state('complete',completed_generations=6000,report='comparison/report.md')
    except Exception as exc:
        state('failed',error=str(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
