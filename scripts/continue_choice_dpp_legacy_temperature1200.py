"""Own-container supervisor for legacy-Score softmax Mixture with matched RNG."""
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
ARMS={'t15':('choice_dpp_b095_legacy_score_t15_1200_crn','jev_choice_dpp_r16_e1_b095_legacy_score_t15_crn'),
      't20':('choice_dpp_b095_legacy_score_t20_1200_crn','jev_choice_dpp_r16_e1_b095_legacy_score_t20_crn')}
OUT=None
PREFIX=None
ARM=None
METHOD=None
SCRIPT='/workspace/scripts/run_choice_dpp_legacy_temperature1200.py' 


def read(p):return json.loads(p.read_text())
def save(p,v):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def docker(*args):return subprocess.check_output(['docker',*args],text=True,timeout=90).strip()
def stopped():return (OUT/'stop_requested.json').exists()
def state(stage,**kw):save(OUT/'controller_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw))
def inspect(name):
    found=docker('ps','-a','--filter','name=^/'+name+'$','--format','{{.ID}}')
    return json.loads(docker('inspect',name))[0] if found else None
def gpu_free(gpu):
    values=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    available=any(int(v.split(',')[0])==gpu and int(v.split(',')[1])<256 and int(v.split(',')[2])==0 for v in values.splitlines())
    if not available:return False
    ids=docker('ps','-q').split()
    if ids:
        for info in json.loads(docker('inspect',*ids)):
            for req in info['HostConfig'].get('DeviceRequests') or []:
                if req.get('Count')==-1 or str(gpu) in (req.get('DeviceIDs') or []):return False
    return True
def step(stage,gpu=False):
    name=PREFIX+stage
    while True:
        if stopped():raise RuntimeError('Own experiment stop marker present')
        info=inspect(name)
        if info is None:
            p=read(OUT/'protocol.json'); device=p['physical_gpu']
            if gpu and not gpu_free(device):state('waiting_for_gpu',physical_gpu=device,next_stage=stage);time.sleep(15);continue
            image=p['inference_image'] if gpu else p['analysis_image']
            args=['run','-d','--name',name,'--network','none','--shm-size','2g','--user',f'{os.getuid()}:{os.getgid()}',
                  '-e','PYTHONUNBUFFERED=1','-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/tmp/hf','-e','TRANSFORMERS_OFFLINE=1',
                  '-e','OMP_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=2','-e','MKL_NUM_THREADS=2',
                  '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=','-e','MPLCONFIGDIR=/tmp/mpl',
                  '-v',f'{ROOT}:/workspace:ro','-v',f'{OUT}:/workspace/reports/{OUT.name}:rw',
                  '-w','/workspace','--entrypoint','python']
            if gpu:args+=['--gpus','device='+str(device)]
            command=['/workspace/scripts/audit_choice_dpp_legacy_temperature1200.py','--final','--arm',ARM] if stage=='audit' else [SCRIPT,stage,'--arm',ARM]
            cid=docker(*args,image,*command)
            jobs=read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
            jobs[stage]=dict(container_id=cid,name=name,physical_gpu=device if gpu else None,started_unix=time.time());save(OUT/'jobs.json',jobs)
            info=inspect(name)
        if info['State']['Running']:
            progress=read(OUT/METHOD/'status.json') if (OUT/METHOD/'status.json').exists() else {}
            state(stage,container=name,progress=progress);time.sleep(15);continue
        if info['State']['ExitCode']!=0 or info['State'].get('OOMKilled'):raise RuntimeError(stage+' failed; inspect '+name)
        return


def main():
    global OUT,PREFIX,ARM,METHOD
    ap=argparse.ArgumentParser();ap.add_argument('--launch',action='store_true');ap.add_argument('--arm',choices=['t15','t20'],required=True);a=ap.parse_args()
    ARM=a.arm;name,METHOD=ARMS[ARM];OUT=ROOT/'reports'/name;PREFIX='jev-dpp-legacy-temp-'+ARM+'-' 
    if a.launch:
        assert (OUT/'protocol.json').exists() and not stopped()
        env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ['TOKEN','SECRET','API_KEY'])}
        with (OUT/'controller.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--arm',ARM],cwd=ROOT,env=env,
                  stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        save(OUT/'launch.json',dict(pid=proc.pid,physical_gpu=read(OUT/'protocol.json')['physical_gpu'],started_unix=time.time()))
        print('LAUNCHED Choice+DPP full1200 supervisor',proc.pid);return
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        step('preflight',True);step('run',True);step('analyze');step('audit')
        assert read(OUT/'summary.json')['complete'] and read(OUT/'completion_audit.json')['passed']
        assert read(OUT/'independent_completion_audit.json')['passed']
        state('complete',new_generations=1200,compared_records=16800,report='comparison/report.md')
    except Exception as exc:
        state('failed',error=str(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
