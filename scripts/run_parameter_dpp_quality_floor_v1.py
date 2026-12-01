"""Unlabelled offline beta audit, rho16/eta1/kernel/Choice/fusion rule frozen."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from parameter_dpp_quality_floor import select

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/parameter_dpp_quality_floor_v1'
PARAM = ROOT/'reports/parameter_dpp_v1'
PREVIOUS = ROOT/'reports/choice_dpp_r16_prob1200'
BETAS = [1., .98, .95, .9375, .93, .90, .80, 0.]
CODE = ['scripts/parameter_dpp_quality_floor.py', 'scripts/run_parameter_dpp_quality_floor_v1.py',
        'scripts/audit_parameter_dpp_quality_floor_v1.py', 'tests/test_parameter_dpp_quality_floor.py',
        'scripts/parameter_dpp.py', 'scripts/parameter_dpp_refinement.py']


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tag(beta): return 'beta_'+str(beta).replace('.', '_')


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def csvsave(path, values):
    with Path(path).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)


def verify():
    p = read(OUT/'protocol.json')
    for name, value in p['source_sha256'].items():
        assert sha(ROOT/name) == value, name
    return p


def prepare():
    if (OUT/'protocol.json').exists(): return verify()
    OUT.mkdir(parents=True, exist_ok=True)
    old = read(PREVIOUS/'protocol.json')
    for name, value in old['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in old['files'].items(): assert sha(PREVIOUS/name) == value, name
    assert read(PREVIOUS/'completion_audit.json')['passed']
    assert read(PREVIOUS/'independent_completion_audit.json')['passed']
    assert read(PARAM/'kernel_validation.json')['passed']
    assert sha(PARAM/'parameter_kernel.npy') == read(PARAM/'kernel_validation.json')['kernel_sha256']
    assert read(PARAM/'choices.json') == read(PREVIOUS/'choices.json')
    sources = dict(old['source_sha256'])
    for path in [PARAM/'parameter_kernel.npy', PARAM/'parameter_gram.npy', PARAM/'parameter_norms.npy',
                 PARAM/'kernel_validation.json', PARAM/'adapter_registry.json', PARAM/'choices.json',
                 PREVIOUS/'protocol.json', PREVIOUS/'mixtures.json', PREVIOUS/'mapping.json',
                 PREVIOUS/'original_partitions.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for name in CODE:
        sources[name] = sha(ROOT/name)
        target = OUT/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    protocol = dict(version='parameter-dpp-quality-floor-v1', rho=16., eta=1., betas=BETAS,
        requests=1200, pool=193, logical_selection_runs=1200*len(BETAS),
        formula='q_i_squared = rho * ((1-beta) + beta * (p_i/p_max)**eta)',
        candidates='Only original Choice p>0, before applying any floor; stable expert-ID order',
        solver='Existing forward Cholesky greedy plus strict add/delete/1-swap, tol=log1p(1e-10); no jitter or k cap',
        kernel='Original route-B exact normalized parameter Gram; no kernel shrinkage or feature change',
        fusion='Unchanged: original selected Choice p / math.fsum(selected p); floor is NEVER a fusion weight',
        beta_grid_rationale='Legacy1; near1; near diagonal boundary15/16; lower-floor controls; constant-quality0',
        selection_endpoints='beta1 must reproduce legacy; beta0 is constant q2=16',
        model_generations=0, api_calls=0, gpu_forwards=0, quality_labels_used=False,
        no_automatic_quality_evaluation=True, no_default_beta_selected=True,
        source_sha256=sources)
    save(OUT/'protocol.json', protocol)
    save(OUT/'controller_status.json', dict(stage='prepared', updated_unix=time.time()))
    return protocol


def contexts():
    K = np.load(PARAM/'parameter_kernel.npy'); G = np.load(PARAM/'parameter_gram.npy')
    registry = read(PARAM/'adapter_registry.json'); ids = [r['expert_id'] for r in registry]
    choices = read(PARAM/'choices.json'); old = read(PREVIOUS/'mixtures.json')
    mapping = read(PREVIOUS/'mapping.json'); parts = read(PREVIOUS/'original_partitions.json')
    locations = {rid: task for task, values in mapping.items() for rid in values}
    assert len(choices) == len(locations) == 1200
    full_novelty = {}
    for rid, p in choices.items():
        c = sorted([i for i, e in enumerate(ids) if p[e] > 0], key=lambda i: ids[i])
        full_novelty[rid] = 1/np.diag(np.linalg.inv(K[np.ix_(c, c)]))
    return K, G, ids, choices, old, locations, parts, full_novelty


def summarize(beta, items):
    return dict(beta=beta, quality_floor=16*(1-beta), requests=len(items),
        mean_candidates=statistics.mean(r['candidates'] for r in items),
        mean_k=statistics.mean(r['k'] for r in items), min_k=min(r['k'] for r in items), max_k=max(r['k'] for r in items),
        mean_selected_mass=statistics.mean(r['selected_mass'] for r in items),
        min_selected_mass=min(r['selected_mass'] for r in items),
        prior_excluded=sum(r['prior_excluded'] for r in items),
        geometry_excluded=sum(r['geometry_excluded'] for r in items),
        full_choice_sets=sum(r['same_full'] for r in items),
        full_sets_globally_certified=sum(r['full_certificate'] for r in items),
        changed_from_beta1=sum(r['changed_from_beta1'] for r in items),
        requests_losing_baseline_members=sum(r['baseline_members_lost'] > 0 for r in items),
        baseline_members_lost=sum(r['baseline_members_lost'] for r in items),
        baseline_members_added=sum(r['baseline_members_added'] for r in items),
        mean_coefficient_amplification=statistics.mean(r['amplification'] for r in items),
        mean_max_mixture_weight=statistics.mean(r['max_mixture_weight'] for r in items),
        mean_original_fp32_update_change_ratio=statistics.mean(r['update_change_ratio'] for r in items),
        minimum_diagonal=min(r['min_diagonal'] for r in items),
        local_moves=sum(r['local_moves'] for r in items),
        mean_solver_ms=statistics.mean(r['solver_ms'] for r in items))


def run():
    p = prepare()
    if (OUT/'summary.json').exists() and read(OUT/'summary.json').get('complete'):
        assert read(OUT/'completion_audit.json')['passed']; print('Already complete; sources verified'); return
    K, G, ids, choices, old, locations, parts, full_novelty = contexts()
    all_features, results, subsets, selection_hashes = [], [], {}, {}
    for bi, beta in enumerate(BETAS):
        name = tag(beta); selections = {}; features = []
        for i, (rid, probs) in enumerate(choices.items()):
            begun = time.perf_counter(); r = select(probs, K, ids, beta=beta)
            elapsed = 1000*(time.perf_counter()-begun)
            if beta == 1.:
                for key in ['indices', 'expert_ids', 'weights', 'greedy', 'refined', 'logdet']:
                    assert r[key] == old[rid][key], (rid, key)
            c, S = r['candidates'], set(r['indices']); reference = set(old[rid]['indices'])
            q2 = np.asarray(r['quality_squared'])
            D = {c[j] for j in np.flatnonzero(q2 > 1+1e-10)}
            assert S <= D
            full_min_residual = float(np.min(q2*full_novelty[rid]))
            full_certificate = full_min_residual > 1+1e-10
            if full_certificate: assert S == set(c)
            if beta == 0.: assert S == set(c)
            before = np.array([probs[e] for e in ids])
            after = np.zeros(193); after[r['indices']] = r['weights']
            base_norm2 = float(before@G@before); delta = after-before
            f = dict(beta=beta, request_id=rid, task=locations[rid], original_partition=parts[rid],
                     candidates=len(c), k=r['k'], selected_mass=r['selected_choice_mass'],
                     prior_excluded=len(c)-len(D), geometry_excluded=len(D)-len(S),
                     same_full=int(S == set(c)), full_certificate=int(full_certificate),
                     full_min_schur_residual=full_min_residual,
                     changed_from_beta1=int(S != reference), baseline_members_lost=len(reference-S),
                     baseline_members_added=len(S-reference), amplification=1/r['selected_choice_mass'],
                     max_mixture_weight=max(r['weights']), min_diagonal=float(q2.min()),
                     update_change_ratio=math.sqrt(max(0., float(delta@G@delta))/base_norm2),
                     solver_ms=elapsed, local_moves=len(r['refined']['trace']))
            features.append(f); selections[rid] = r
            if (i+1) % 100 == 0:
                save(OUT/'controller_status.json', dict(stage='selection', beta=beta,
                    completed=bi*1200+i+1, total=9600, config_completed=i+1, updated_unix=time.time()))
                print('PROGRESS', beta, i+1, '/1200', flush=True)
        path = OUT/'selections'/f'{name}.json'; save(path, selections); selection_hashes[str(path.relative_to(OUT))] = sha(path)
        results.append(summarize(beta, features)); all_features.extend(features)
        subsets[name] = {partition: summarize(beta, [r for r in features if r['original_partition'] == partition])
                         for partition in ['development', 'holdout', 'reserve']}
        print('CONFIG', json.dumps(results[-1]), flush=True)
    verify()
    csvsave(OUT/'request_features.csv', all_features); csvsave(OUT/'beta_summary.csv', results)
    summary = dict(selection_complete=True, requests=1200, logical_selection_runs=9600,
                   results=results, original_partition_selection_statistics=subsets,
                   selection_sha256=selection_hashes, beta1_legacy_matches=1200,
                   beta0_full_choice_sets=1200, model_generations=0, api_calls=0,
                   quality_labels_used=False, selected_default_beta=None,
                   kernel_min_eigenvalue=float(np.linalg.eigvalsh(K)[0]),
                   protocol_sha256=sha(OUT/'protocol.json'))
    save(OUT/'selection_summary.json', summary)
    save(OUT/'controller_status.json', dict(stage='independent_audit', updated_unix=time.time()))
    from audit_parameter_dpp_quality_floor_v1 import audit
    audit()
    assert read(OUT/'completion_audit.json')['passed']
    summary.update(complete=True, audit_passed=True)
    save(OUT/'summary.json', summary); report(summary)
    save(OUT/'controller_status.json', dict(stage='complete', selection_runs=9600,
        model_generations=0, api_calls=0, updated_unix=time.time()))


def report(s):
    lines = ['# Parameter DPP质量因子下限：纯离线beta审计', '',
        '固定rho=16、eta=1、193池、原始Choice正支持、Route B Kernel、贪心+严格add/delete/1-swap；只增加质量因子下限。零概率专家不复活，Mixture仍使用原p在选集内归一化，不能把floored质量因子当融合权重。', '',
        '`q_i² = 16 [(1-beta) + beta (p_i/p_max)]`', '',
        '同1200请求×8个事前冻结beta，共9600次离线选取，0模型生成、0API、未读取质量标签。beta1复现旧1200选集/权重/求解轨迹与目标；beta0全部保留原正概率候选。没有选择新的生产beta或启动质量评测。', '',
        '|beta|理论下限|平均k|平均保留p质量|纯对角排除条目|几何额外排除条目|全候选请求数|',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in s['results']:
        lines.append(f"|{r['beta']:g}|{r['quality_floor']:.3f}|{r['mean_k']:.4f}|{r['mean_selected_mass']:.4%}|{r['prior_excluded']}|{r['geometry_excluded']}|{r['full_choice_sets']}|")
    lines += ['', '理论下限rho(1-beta)>1是无纯质量对角排除的充分条件。rho16下beta<15/16满足；等号beta=15/16时，对本轮p>0候选也均严格大于1（数值审计另按tol1e-10核验）。这不意味着所有候选都满足条件Schur增益，Kernel仍可能排除成员。', '',
        '单位核对角时，纯质量阈值由(p/p_max)>[1/16-(1-beta)]/beta给出（beta>0），右边<=0时所有正概率通过。删除条目按对角可行支持与最终选集作代数分解，不是质量收益的因果分摊。', '',
        '|beta|平均系数放大|平均最大融合权重|相对原FP32融合更新改变量|丢失旧选集成员的请求|',
        '|---:|---:|---:|---:|---:|']
    for r in s['results']:
        lines.append(f"|{r['beta']:g}|{r['mean_coefficient_amplification']:.4f}|{r['mean_max_mixture_weight']:.4f}|{r['mean_original_fp32_update_change_ratio']:.4%}|{r['requests_losing_baseline_members']}|")
    lines += ['', '减弱质量概率倾斜会逐项增大q²，但重新优化的选集一般不保证嵌套；不能预设它只是给旧集合回补。这里的参数Gram更新距离仅为原始FP32参数代理，不是BF16激活或质量证明。', '',
        '## 验证与解释边界', '',
        '- 6项测试覆盖beta1旧方法复现、beta0端点、质量阈值边界、零支持不复活、完全重复仍被核排除、原p融合和小规模精确目标。',
        '- 独立审计不调用新的质量因子构造函数，直接重算每条L、slogdet、原p权重与全add/delete/1-swap邻域；小n固定样本另枚举精确MAP目标。',
        '- 若全候选集合中每个成员相对其余所有成员的Schur残差均>1，则所有更小条件集的add残差也>1，完整候选集合为全局目标最优；只对通过该证书的实例给这个结论。其余实例只给邻域局部最优，精确子样本结果另列审计。',
        '- 保留更多概率质量、减少系数放大并不直接证明EM恢复。不得引用旧采样流的输出作为新beta质量；没有新生产默认值。原240/120/840划分仅附选集统计，均不是新未见质量测试。',
        '- 当前版本只改变质量因子，没有核收缩、保留质量约束、融合规则更改或生成种子改动。', '',
        '产物：beta_summary.csv、request_features.csv（9600行）、selections/*.json、summary.json、completion_audit.json、quality_floor_audit.png/pdf和冻结protocol/code_snapshot。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    verify(); s = read(OUT/'summary.json'); assert s['complete']
    r = s['results']; x = np.arange(len(r)); labels = [str(v['beta']) for v in r]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    axes[0].plot(x, [v['mean_k'] for v in r], marker='o', color='#397f96')
    axes[0].axhline(r[0]['mean_candidates'], color='gray', linestyle='--', label='All positive Choice')
    axes[0].set(title='Selected adapters', ylabel='Mean k'); axes[0].legend()
    axes[1].plot(x, [100*v['mean_selected_mass'] for v in r], marker='o', color='#397f96')
    axes[1].set(title='Retained original Choice probability', ylabel='Mean mass (%)', ylim=(75, 101))
    axes[2].bar(x, [v['prior_excluded'] for v in r], label='Quality diagonal', color='#d59b60')
    axes[2].bar(x, [v['geometry_excluded'] for v in r], bottom=[v['prior_excluded'] for v in r], label='Geometry beyond diagonal', color='#397f96')
    axes[2].set(title='Removed request-adapter memberships', ylabel='Total removed'); axes[2].legend()
    for ax in axes: ax.set_xticks(x, labels, rotation=45); ax.set_xlabel('beta (decreasing)')
    fig.suptitle('rho16 / eta1: offline selection only, no quality evaluation')
    for ext in ['png', 'pdf']: fig.savefig(OUT/f'quality_floor_audit.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prepare', 'run', 'plot']); args = ap.parse_args()
    globals()[args.stage]()
