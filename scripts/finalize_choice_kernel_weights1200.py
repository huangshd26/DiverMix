"""Deliver only after all three runs, audits and actual PNG/PDF review."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import run_choice_kernel_weights1200 as run

ROOT,SOURCE=run.ROOT,run.SOURCE
read,sha,save=run.read,run.sha,run.save

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--visuals-reviewed',action='store_true');args=parser.parse_args()
    assert args.visuals_reviewed,'Inspect the combined PNG and PDF before delivery'
    assert read(SOURCE/'controller_status.json')['stage']=='complete'
    s=read(SOURCE/'comparison/summary.json');a=read(SOURCE/'comparison/completion_audit.json')
    assert s['complete'] and a['passed'] and len(s['methods'])==26 and s['new_api_calls']==0
    for n,h in a['source_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in a['output_sha256'].items():assert sha(SOURCE/'comparison'/n)==h,n
    arms={}
    for v in run.VARIANTS:
        run.configure(v);p=run.verify(True);root=run.OUT
        for f in ['adaptation_passed.json','preflight/passed.json','completion_audit.json','independent_completion_audit.json']:
            assert read(root/f)['passed']
        assert read(root/run.METHOD/'done.json')['samples']==1200
        arms[v]=dict(root=root,protocol=p,method=run.METHOD)
    jobs=read(SOURCE/'jobs.json');assert len(jobs)==19,len(jobs);resources=[]
    for name,job in jobs.items():
        info=json.loads(subprocess.check_output(['docker','inspect',job['container_id']],text=True))[0]
        state=info['State'];assert not state['Running'] and state['ExitCode']==0 and not state.get('OOMKilled'),name
        assert info['HostConfig']['NetworkMode']=='none'
        rw=[m for m in info['Mounts'] if m['RW']];root=SOURCE if job['variant'] is None else arms[job['variant']]['root']
        assert len(rw)==1 and Path(rw[0]['Source'])==root
        p=arms[job['variant'] or 'quality']['protocol'];gpu=job['stage'] in ['adapt','preflight','run']
        assert info['Image']==p['inference_image' if gpu else 'analysis_image']
        if gpu:
            requests=info['HostConfig']['DeviceRequests'];assert len(requests)==1 and requests[0]['DeviceIDs']==[str(job['physical_gpu'])]
        resources.append(dict(name=name,stage=job['stage'],variant=job['variant'],physical_gpu=job['physical_gpu'],
            exit_code=0,oom=False,network='none',writable_root=str(root),image=info['Image']))
    for name,n in [('request_scores.csv',31200),('unit_scores.csv',624),('family_scores.csv',20),('paired_requests.csv',1200)]:
        with (SOURCE/'comparison'/name).open() as f:assert sum(1 for _ in csv.DictReader(f))==n
    log=(SOURCE/'tests.log').read_text();assert 'Ran 16 tests' in log and 'OK' in log and 'FAILED' not in log
    save(SOURCE/'resource_audit.json',dict(passed=True,containers=resources,new_api_calls=0,
        new_formal_generations=3600,engineering_generations=60,old_hashes_verified=True,
        only_choice_and_kernel_weight_inputs=True))
    lines=['# 固定Choice/DPP选集：三种无Score动态权重完整1200实验','',
        '三组各1200条、20任务家族、193专家，共3600次新正式生成。所有适配、预检、主审计、独立审计及最终31200记录汇总审核通过。',
        '仅使用原Choice和Parameter Kernel构造权重，0新API，不输入任何旧Score。固定原beta.95 DPP成员/k、原生BF16 Mixture幅度、逐请求参考RNG和原首行EM。',
        '质量q²=16[.05+.95p/pmax]；nu=1/diag(inv(K_S))。质量/Kernel/联合的d分别q²、nu、q²nu；三个变体均w=normalize(d/(1+d))。',
        '无删除、等权插值或专家范数处理。原23方法复用但重新解码计分；对照中的旧Score只用于历史结果比较。','',
        '|方法|宏20 EM|同源12|BBH8|','|---|---:|---:|---:|']
    labels=dict(run.LABELS)
    for m in s['methods']:
        v=s['totals'][m];lines.append(f"|{labels[m]}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    lines+=['','|新方案相对等权|宏EM差pp|配对95%区间pp|胜/平/负|','|---|---:|---|---:|']
    for m in s['new_methods']:
        c=s['comparisons'][m+'_vs_'+run.EQUAL_METHOD]
        lines.append(f"|{labels[m]}|{100*c['delta']:+.4f}|[{100*c['ci95'][0]:+.4f},{100*c['ci95'][1]:+.4f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    lines+=['','19阶段容器全部Exit0、无OOM，禁网、固定镜像、各自输出目录读写、GPU设备和全部旧hash核验通过；实际PNG/PDF目视核验完成。',
        '配对bootstrap在任务内重采样2000次，seed20261103，多比较未校正。历史1200已多轮使用、单生成seed，不能作为新的独立泛化确认。',
        'DPP条件保留概率是模型概率，不是已校准答对概率或单专家因果贡献。未自动变更默认。完整三组互比、历史对照、逐请求/单元/家族CSV及区间见comparison目录。']
    report='\n'.join(lines)+'\n';(SOURCE/'final_report.md').write_text(report)
    doc=ROOT/'docs/choice_kernel_weights1200_experiment.md';doc.write_text(report)
    headline=[]
    for v,item in arms.items():
        t=s['totals'][item['method']];headline.append(f"{v}={100*t['macro']:.8f}/{100*t['same_source']:.8f}/{100*t['bbh']:.8f}")
    agent=ROOT/'AGENTS.md';agent.write_text('## 最新完成：无Score Choice/Kernel三变体各1200（2026-11-09）\n\n'+
        '全部完成，不重启旧实验/自动追加。'+ '; '.join(headline)+'（宏20/同源12/BBH8百分数）。OUT reports/choice_kernel_weights1200_crn及quality/kernel/joint三个arm。固定原Choice/DPP S/k及native幅度/RNG/原EM；d=q²/nu/q²nu，w=normalize(d/(1+d))，0API/0Score权重输入，无删除/插值/范数处理。测试及3组独立权重核验、60工程/3600正式、各28800主独立与最终31200记录passed；19容器Exit0无OOM/禁网各自RW，PNG/PDF实查，资源/旧hash/CSV31200/624/20/1200交付通过。final_report/resource_audit/delivery_audit和docs/choice_kernel_weights1200_experiment.md。历史1200非新独立确认，不自动推广默认。\n\n'+agent.read_text())
    files=['final_report.md','resource_audit.json','tests.log','experiment.json']
    save(SOURCE/'delivery_audit.json',dict(passed=True,new_formal_generations=3600,requests=1200,methods=26,
        records=31200,new_api_calls=0,score_weight_inputs=False,container_count=19,visuals_reviewed=True,
        default_changed=False,old_sources_unchanged=True,outputs_sha256={n:sha(SOURCE/n) for n in files},
        documentation_sha256=sha(doc),comparison_audit_sha256=sha(SOURCE/'comparison/completion_audit.json')))
    print(json.dumps(dict(passed=True,totals={m:s['totals'][m] for m in s['new_methods']}),ensure_ascii=False))

if __name__=='__main__':main()
