"""GPU0 uniform FLA full20 continuation; preserve and restore native queue on failure."""
import fcntl
import signal
import subprocess
import sys
import flash12_t175_fla_full20_v1 as variant
from flash12_t175_fla_full20_v1 import ROOT,OUT,ORIGINAL,METHOD,read,atomic,file_sha,verify
import continue_flash12_t175_full20 as controller
from continue_flash12_t175_full20_gpu0_v2 import gpu_idle

PREFIX='jev-flash12-t175-fla-full20-v1-'
ORIGINAL_DOCKER=controller.docker


def docker(*args):
    args=list(args)
    if args and args[0]=='run':
        if '--tmpfs' in args:
            i=args.index('--tmpfs');del args[i:i+2]
            args+=['--mount',f'type=bind,source={ROOT}/cache/flash12_t175_full20_weights_v1,target=/model,readonly']
        args+=['--mount',f'type=bind,source={ROOT}/cache/flash12_temperature1200_v3_reference_for_full20,target=/run/user/1008/jev-flash12-temperature1200-v3-results,readonly',
            '-e','USER=huangshd','-e','LOGNAME=huangshd','-e','FLA_TRIL_PRECISION=ieee',
            '-e','FLA_DISABLE_BACKEND_DISPATCH=1','-e','TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor',
            '-e','TRITON_CACHE_DIR=/workspace/reports/flash12_t175_fla_full20_v1/triton_cache']
        # Environment/mount options must precede the image and command.
        # The original command suffix is moved behind the inserted Docker options.
        tail_start=args.index('--entrypoint')
        oldtail=args[tail_start:tail_start+3]
        option_start=next((i for i in range(tail_start+3,len(args)) if args[i]=='--mount'),len(args))
        command=args[tail_start+3:option_start];options=args[option_start:]
        args=args[:tail_start]+options+oldtail
        if command==['scripts/flash12_t175_full20_native.py']:stage='native'
        else:
            assert command[0]=='scripts/flash12_t175_full20.py';stage=command[1]
        args+=['scripts/flash12_t175_fla_full20_v1.py',stage]
    return ORIGINAL_DOCKER(*args)


def restore_original(reason):
    handoff=read(OUT/'handoff.json')
    assert all(file_sha(ORIGINAL/'native_choices'/n)==h for n,h in handoff['preserved_original_choice_files'].items())
    for key,name in [('native','jev-flash12-t175-full20-v1-native'),('routing','jev-flash12-t175-full20-v1-routing')]:
        c=controller.inspect(name);assert c['Id']==handoff[key+'_id']
        if not c['State']['Running']:ORIGINAL_DOCKER('start',name)
    result=subprocess.check_output([sys.executable,str(ROOT/'scripts/continue_flash12_t175_full20_gpu0_v3.py'),'--launch'],cwd=ROOT,text=True)
    atomic(OUT/'fallback_restoration.json',dict(reason=reason,original_queue_restored=True,launch=result.strip(),unix=variant.time.time()))


def run():
    variant.bind();controller.OUT=OUT;controller.METHOD=METHOD;controller.PREFIX=PREFIX
    controller.verify=verify;controller.prepare=variant.prepare;controller.stop=variant.stop
    controller.seal=variant.seal;controller.gpu_idle=gpu_idle;controller.docker=docker
    try:controller.main()
    except BaseException as exc:
        # controller.main already stops only the new variant's companion containers.
        restore_original(str(exc));raise


def launch():
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'handoff.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (OUT/'launch.json').exists(),'FLA full20 already launched'
    variant.prepare()
    native=controller.inspect('jev-flash12-t175-full20-v1-native')
    routing=controller.inspect('jev-flash12-t175-full20-v1-routing')
    assert native['State']['Running'] and native['Config']['Cmd']==['scripts/flash12_gpu0_choice_resume_v1.py']
    pid=read(ORIGINAL/'launch.json')['pid']
    assert b'continue_flash12_t175_full20_gpu0_v3.py' in (variant.Path('/proc')/str(pid)/'cmdline').read_bytes()
    preserved={p.name:file_sha(p) for p in (ORIGINAL/'native_choices').glob('*.json')}
    atomic(OUT/'handoff.json',dict(native_id=native['Id'],routing_id=routing['Id'],prior_supervisor_pid=pid,
        preserved_original_choice_files=preserved,original_protocol_sha256=file_sha(ORIGINAL/'protocol.json'),
        uniform_FLA_results_required=True,reuse_FLA_quality_results=1200,only_GPU0=True,unix=variant.time.time()))
    try:
        variant.os.kill(pid,signal.SIGTERM)
        ORIGINAL_DOCKER('stop','--time','30','jev-flash12-t175-full20-v1-native')
        ORIGINAL_DOCKER('stop','--time','30','jev-flash12-t175-full20-v1-routing')
        # Capture any final atomic writes committed while stopping the original worker.
        handoff=read(OUT/'handoff.json');handoff['preserved_original_choice_files']={p.name:file_sha(p) for p in (ORIGINAL/'native_choices').glob('*.json')}
        atomic(OUT/'handoff.json',handoff)
        with (OUT/'controller.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,str(variant.Path(__file__).resolve())],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=child.pid,started_unix=variant.time.time(),only_GPU0=True,
            controller_sha256=file_sha(variant.Path(__file__))))
        print('LAUNCHED_FLA_FULL20',child.pid,flush=True)
    except BaseException as exc:restore_original(str(exc));raise


if __name__=='__main__':
    if '--launch' in sys.argv:launch()
    else:run()
