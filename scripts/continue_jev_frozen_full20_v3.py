"""Durable full-v3 supervisor. Choice is authorized separately; never stores a key."""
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
OUT=ROOT/'reports/jev_frozen_kernel075_full20_v3'
PREFIX='jev-frozen-full20-v3-'
STAGES=['assets','adapt','routing','audit_routing','gpu_chain','analyze','audit_final']
GPU_STAGES=['adapt','gpu_chain']
IDLE={}

def read(p):return json.loads(p.read_text())
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def docker(*args):return subprocess.check_output(['docker',*args],text=True,timeout=90).strip()
def inspect(name):return json.loads(docker('inspect',name))[0] if docker('ps','-a','--filter','name=^/'+name+'$','--format','{{.ID}}') else None
def status(stage,**v):save(OUT/'controller_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**v))
def free_gpu():
 rr=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 free=[int(r.split(',')[0]) for r in rr.splitlines() if int(r.split(',')[1])<256 and int(r.split(',')[2])==0]
 ids=docker('ps','-q').split()
 for info in json.loads(docker('inspect',*ids)) if ids else []:
  for req in info['HostConfig'].get('DeviceRequests') or []:
   if req.get('Count')==-1:return None
   free=[g for g in free if str(g) not in (req.get('DeviceIDs') or [])]
 now=time.monotonic()
 for g in [0,1,2]:
  if g in free:IDLE.setdefault(g,now)
  else:IDLE.pop(g,None)
 return next((g for g in [0,1,2] if g in free and now-IDLE[g]>=45),None)

def launch(stage):
 gpu=stage in GPU_STAGES;device=free_gpu() if gpu else None
 if gpu and device is None:return None
 p=read(OUT/'protocol.json');name=PREFIX+stage.replace('_','-')
 args=['run','-d','--name',name,'--network','none','--shm-size','2g','--user',f'{os.getuid()}:{os.getgid()}',
  '-e','PYTHONUNBUFFERED=1','-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/tmp/hf','-e','TRANSFORMERS_OFFLINE=1',
  '-e','OMP_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=2','-e','MKL_NUM_THREADS=2','-e','PYTHONDONTWRITEBYTECODE=1',
  '-e','PYTHONPATH=','-e','MPLCONFIGDIR=/tmp/mpl','-v',f'{ROOT}:/workspace:ro',
  '-v',f'{OUT}:/workspace/reports/{OUT.name}:rw','-w','/workspace','--entrypoint','python']
 if gpu:args+=['--gpus','device='+str(device),'-e','JEV_PHYSICAL_GPU='+str(device)]
 cid=docker(*args,p['inference_image' if gpu else 'analysis_image'],'/workspace/scripts/run_jev_frozen_full20_v3.py',stage)
 jobs=read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
 jobs[name]=dict(container_id=cid,stage=stage,physical_gpu=device,started_unix=time.time());save(OUT/'jobs.json',jobs)
 return inspect(name)

def deliver():
 import hashlib
 assert read(OUT/'completion_audit.json')['passed'] and read(OUT/'independent_completion_audit.json')['passed']
 p=read(OUT/'protocol.json');jobs=read(OUT/'jobs.json');assert len(jobs)==7
 resources=[]
 for name,j in jobs.items():
  info=inspect(name);s=info['State'];assert not s['Running'] and s['ExitCode']==0 and not s.get('OOMKilled')
  assert info['HostConfig']['NetworkMode']=='none'
  rw=[m for m in info['Mounts'] if m['RW']];assert len(rw)==1 and Path(rw[0]['Source'])==OUT
  gpu=j['stage'] in GPU_STAGES;assert info['Image']==p['inference_image' if gpu else 'analysis_image']
  if gpu:assert info['HostConfig']['DeviceRequests'][0]['DeviceIDs']==[str(j['physical_gpu'])]
  resources.append(dict(name=name,stage=j['stage'],gpu=j['physical_gpu'],exit_code=0,oom=False,image=info['Image'],network='none'))
 save(OUT/'resource_audit.json',dict(passed=True,containers=resources,formal_generations=55046,engineering_generations=20,
  choice_api_cost=read(OUT/'choice_audit.json')['cost'],score_calls=0,visual_review_pending=True))
 (ROOT/'docs/jev_frozen_full20_v3_experiment.md').write_bytes((OUT/'comparison/report.md').read_bytes())
 a=read(OUT/'delivery_audit.json');a['resource_audit_passed']=True
 a['files']['resource_audit.json']=hashlib.sha256((OUT/'resource_audit.json').read_bytes()).hexdigest()
 a['files']['final_report.md']=hashlib.sha256((OUT/'final_report.md').read_bytes()).hexdigest();save(OUT/'delivery_audit.json',a)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--launch',action='store_true');a=ap.parse_args()
 if a.launch:
  assert (OUT/'protocol.json').exists() and not (OUT/'stop_requested.json').exists()
  if (OUT/'launch.json').exists():
   pid=read(OUT/'launch.json')['pid']
   try:os.kill(pid,0)
   except ProcessLookupError:pass
   else:raise RuntimeError('Own supervisor already active')
  env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ['TOKEN','SECRET','API_KEY'])}
  with (OUT/'controller.log').open('a') as log:
   child=subprocess.Popen([sys.executable,str(Path(__file__).resolve())],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
    stdout=log,stderr=log,start_new_session=True)
  save(OUT/'launch.json',dict(pid=child.pid,started_unix=time.time()));print('LAUNCHED',child.pid);return
 lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  for stage in STAGES:
   while True:
    if (OUT/'stop_requested.json').exists():raise RuntimeError('Own stop requested')
    if stage=='routing' and not (OUT/'choice_audit.json').exists():
     choice=read(OUT/'choice_status.json') if (OUT/'choice_status.json').exists() else {}
     if choice.get('errors'):raise RuntimeError('Choice API stopped on error; successes preserved; no generation')
     status('waiting_for_choice',choice=choice,next_stage=stage);time.sleep(15);continue
    info=inspect(PREFIX+stage.replace('_','-'))
    if info is None:info=launch(stage)
    if info is None:status('waiting_for_gpu',next_stage=stage);time.sleep(15);continue
    if info['State']['Running']:
     name='jev_frozen_choice_dpp_kernel075/status.json'
     progress=read(OUT/name) if (OUT/name).exists() else {}
     status(stage,physical_gpu=read(OUT/'jobs.json')[PREFIX+stage.replace('_','-')]['physical_gpu'],generation=progress)
     time.sleep(15);continue
    if info['State']['ExitCode']!=0 or info['State'].get('OOMKilled'):raise RuntimeError('Own stage failed: '+stage)
    break
  deliver();status('complete',formal_generations=55046,records_compared=275230,report='final_report.md',chart_visual_review_pending=True)
 except Exception as e:
  status('failed',error=str(e),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
