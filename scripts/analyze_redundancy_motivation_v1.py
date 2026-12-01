"""Independent token decoding, frozen scoring, paired bootstrap and report."""
import csv
import json
import time
from collections import defaultdict

import numpy as np
from run_redundancy_motivation_v1 import ROOT, OUT, METHODS, read, save, sha, digest, verify, record_valid


def csvwrite(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    protocol = verify()
    plan = read(OUT / "analysis_plan.json")
    assert sha(ROOT / "scripts/analyze_redundancy_motivation_v1.py") == plan["script_sha256"]
    protocol_hash = sha(OUT / "protocol.json")
    assert plan["protocol_sha256"] == protocol_hash
    jobs, inputs, refs, pairs = [read(OUT / name) for name in
                                ["jobs.json", "inputs.json", "references.json", "pairs.json"]]
    assert len(jobs) == 3672 and len(pairs) == 204
    manifests = {}
    preflight = []
    for shard in [0, 1]:
        done = read(OUT / f"done{shard}.json")
        assert done["passed"] and done["protocol_sha256"] == protocol_hash and done["jobs"] == 1836
        assert not set(manifests) & set(done["output_sha256"])
        manifests.update(done["output_sha256"])
        pre = read(OUT / f"preflight{shard}.json")
        assert pre["passed"] and pre["protocol_sha256"] == protocol_hash
        preflight.append(pre)
    assert len(list((OUT / "generations").glob("*.json"))) == len(manifests) == 3672
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Llama-3.1-8B", local_files_only=True)
    encoded = {}
    for rid, inp in inputs.items():
        token_ids = np.array(tokenizer.encode(inp["request"], truncation=True, max_length=2048), dtype=np.int64)
        import hashlib
        encoded[rid] = (len(token_ids), hashlib.sha256(token_ids.tobytes()).hexdigest())
        assert digest(inp["request"]) == inp["request_sha256"]
    scores, records, rngs, details = {}, {}, defaultdict(set), []
    for job in jobs:
        path = OUT / "generations" / (job["job_id"] + ".json")
        assert sha(path) == manifests[job["job_id"]]
        record = read(path)
        record_valid(record, job, protocol_hash)
        rid, method, seed = job["request_id"], job["method"], job["replicate_seed"]
        assert (record["input_tokens"], record["input_ids_sha256"]) == encoded[rid]
        assert int(record["physical_gpu"]) == job["shard"] + 1
        decoded = tokenizer.decode(record["output_tokens"], skip_special_tokens=True).strip()
        assert decoded == record["decoded"]
        result = score(decoded, refs[rid]["completion"], refs[rid]["task"])
        assert result["primary"] in [0, 1]
        key = (rid, seed, method)
        assert key not in scores
        scores[key], records[key] = float(result["primary"]), record
        rngs[(rid, seed)].add((record["cpu_rng_start_sha256"], record["cuda_rng_start_sha256"]))
        details.append(dict(request_id=rid, task=inputs[rid]["task"], family=inputs[rid]["family"],
                            seed=seed, method=method, em=float(result["primary"]),
                            generation_seconds=record["seconds"], generated_tokens=len(record["output_tokens"])))
    assert len(rngs) == 612 and all(len(v) == 1 for v in rngs.values())
    paired = []
    for row in pairs:
        rid = row["request_id"]
        means = {m: float(np.mean([scores[rid, s, m] for s in [0, 1, 2]])) for m in METHODS}
        paired.append(dict(**row, **{f"em_{m}": v for m, v in means.items()},
            delta=means["ac"]-means["ab"], single_delta=means["c"]-means["b"],
            gain_ab=means["ab"]-max(means["a"], means["b"]),
            gain_ac=means["ac"]-max(means["a"], means["c"])))
    families = sorted({r["family"] for r in paired})
    tasks = sorted({r["task"] for r in paired})
    task_indices = {t: np.array([i for i, r in enumerate(paired) if r["task"] == t]) for t in tasks}
    family_tasks = {f: [t for t in tasks if paired[int(task_indices[t][0])]["family"] == f] for f in families}
    def macro(values, indices=None):
        indices = indices or task_indices
        return float(np.mean([np.mean([np.mean(values[indices[t]]) for t in family_tasks[f] if t in indices])
                              for f in families if any(t in indices for t in family_tasks[f])]))
    totals = {}
    for method in METHODS:
        v = np.array([r["em_" + method] for r in paired])
        totals[method] = dict(macro=macro(v), micro=float(v.mean()),
            families={f: float(np.mean([v[task_indices[t]].mean() for t in family_tasks[f]])) for f in families})
    delta = np.array([r["delta"] for r in paired])
    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    draws = {t: rng.choice(ix, (5000, len(ix)), replace=True) for t, ix in task_indices.items()}
    task_boot = {t: delta[d].mean(1) for t, d in draws.items()}
    family_boot = {f: np.mean([task_boot[t] for t in family_tasks[f]], axis=0) for f in families}
    macro_boot = np.mean(list(family_boot.values()), axis=0)
    micro_boot = sum(task_boot[t] * len(task_indices[t]) for t in tasks) / len(paired)
    family_rows = []
    for f in families:
        ix = [i for i, r in enumerate(paired) if r["family"] == f]
        lower, upper = np.quantile(family_boot[f], [.025, .975])
        family_rows.append(dict(family=f, n=len(ix),
            **{m: totals[m]["families"][f] * 100 for m in METHODS},
            delta_pp=(totals["ac"]["families"][f]-totals["ab"]["families"][f])*100,
            ci_lower_pp=float(lower*100), ci_upper_pp=float(upper*100)))
    def groups(field):
        result = []
        keys = sorted({str(r[field]) for r in paired})
        for key in keys:
            items = [r for r in paired if str(r[field]) == key]
            result.append(dict(group=key, n=len(items),
                               delta_pp=float(np.mean([r["delta"] for r in items])*100)))
        return result
    for r in paired:
        r["triplet"] = "|".join(r[k] for k in ["anchor", "more_redundant", "less_redundant"])
    anchor_groups, triplet_groups = groups("anchor"), groups("triplet")
    leave_one = []
    for anchor in sorted({r["anchor"] for r in paired}):
        remaining = {t: np.array([i for i in ix if paired[int(i)]["anchor"] != anchor], dtype=int)
                     for t, ix in task_indices.items()}
        remaining = {t: ix for t, ix in remaining.items() if len(ix)}
        leave_one.append(dict(excluded_anchor=anchor, n=sum(map(len, remaining.values())),
            covered_families=sum(any(t in remaining for t in ts) for ts in family_tasks.values()),
            delta_pp=100*macro(delta, remaining)))
    summary = dict(complete=True, requests=204, generations=3672, families=9,
        totals=totals, primary=dict(macro_delta=macro(delta), micro_delta=float(delta.mean()),
            macro_ci95=np.quantile(macro_boot,[.025,.975]).tolist(),
            micro_ci95=np.quantile(micro_boot,[.025,.975]).tolist(),
            wins=int((delta>0).sum()), ties=int((delta==0).sum()), losses=int((delta<0).sum())),
        single_delta_macro=macro(np.array([r["single_delta"] for r in paired])),
        gains={m: macro(np.array([r["gain_"+m] for r in paired])) for m in ["ab", "ac"]},
        protocol_sha256=protocol_hash, independent_holdout=False,
        new_choice_calls=0, scoring="Original normalized first-line EM",
        cross_gpu_preflight_tokens_equal=all(preflight[0]["records"][m]["output_tokens"] ==
                                            preflight[1]["records"][m]["output_tokens"] for m in METHODS))
    csvwrite(OUT / "request_seed_scores.csv", details)
    csvwrite(OUT / "paired_request_scores.csv", paired)
    csvwrite(OUT / "family_scores_percent.csv", family_rows)
    csvwrite(OUT / "anchor_effects.csv", anchor_groups)
    csvwrite(OUT / "triplet_effects.csv", triplet_groups)
    csvwrite(OUT / "leave_one_anchor.csv", leave_one)
    save(OUT / "summary.json", summary)
    # Display primary effect and the matched covariates without implying causation.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), constrained_layout=True)
    rows = family_rows + [dict(family="Macro (9 families)", delta_pp=100*summary["primary"]["macro_delta"],
                ci_lower_pp=100*summary["primary"]["macro_ci95"][0],
                ci_upper_pp=100*summary["primary"]["macro_ci95"][1])]
    for i, row in enumerate(rows):
        axes[0].plot([row["ci_lower_pp"],row["ci_upper_pp"]],[i,i],color="tab:blue")
        axes[0].plot(row["delta_pp"],i,"o",color="tab:blue")
    axes[0].set_yticks(range(len(rows)), [r["family"].removeprefix("bbh.") for r in rows])
    axes[0].axvline(0,color="gray",ls="--",lw=1)
    axes[0].set_xlabel("EM difference: A+C minus A+B (pp)")
    axes[0].set_title("Paired quality comparison")
    gaps = np.array([r["residual_gap"] for r in paired])
    edges = np.unique(np.quantile(gaps,[0,.25,.5,.75,1]))
    bin_rows = []
    for i in range(len(edges)-1):
        mask=(gaps>=edges[i]) & ((gaps<=edges[i+1]) if i==len(edges)-2 else (gaps<edges[i+1]))
        ix=np.flatnonzero(mask)
        if len(ix):
            bin_rows.append(dict(lower=float(edges[i]),upper=float(edges[i+1]),n=len(ix),
                mean_gap=float(gaps[ix].mean()),delta_pp=float(delta[ix].mean()*100),
                single_delta_pp=float(np.mean([paired[j]["single_delta"] for j in ix])*100)))
    csvwrite(OUT / "residual_bins.csv", bin_rows)
    axes[1].plot([r["mean_gap"] for r in bin_rows],[r["delta_pp"] for r in bin_rows],"o-",label="Composition AC-AB")
    axes[1].plot([r["mean_gap"] for r in bin_rows],[r["single_delta_pp"] for r in bin_rows],"s--",label="Single adapter C-B")
    axes[1].axhline(0,color="gray",ls=":",lw=1)
    axes[1].set(xlabel="Residual gap (bin mean)",ylabel="Micro EM difference (pp)",
                title="Descriptive residual bins")
    axes[1].legend(fontsize=8)
    axes[2].scatter(gaps,[r["norm_ratio_bc"] for r in paired],s=12,alpha=.5)
    axes[2].axhline(1.25,color="gray",ls="--")
    axes[2].set(xlabel="Residual gap",ylabel="Candidate update norm ratio",
                title="Matching diagnostics (Choice scores equal)")
    fig.savefig(OUT / "paired_motivation.pdf")
    fig.savefig(OUT / "paired_motivation.png",dpi=180)
    plt.close(fig)
    # Representative successes and failures are explicitly illustrative, selected after aggregate analysis.
    examples = []
    for label, predicate in [("win",lambda r:r["delta"]>0),("loss",lambda r:r["delta"]<0),
                             ("tie",lambda r:r["delta"]==0)]:
        eligible = sorted([r for r in paired if predicate(r)], key=lambda r:r["request_id"])
        if eligible:
            r=eligible[0];rid=r["request_id"]
            examples.append(dict(kind=label,selection="post-analysis lexicographically first request",
                pair=r,request=inputs[rid]["request"],reference=refs[rid]["completion"],
                seed0_outputs={m:records[rid,0,m]["decoded"] for m in METHODS}))
    save(OUT / "illustrative_examples.json",examples)
    p=summary["primary"]
    report = [
        "# 配对动机实验：更新冗余与组合生成质量", "",
        "已完成 204 请求 × 6 组 × 3 种子，共 3,672 条生成；历史开发请求，覆盖 9 个家族。",
        "A 为最高 Choice 分数；B、C 的 Choice 分数相同，更新范数比≤1.25，C 相对 A 的更新残差比 B 至少高0.2。",
        "两个组合都采用原生 BF16 等权 sum BA；未按答案筛选配对，未改变原评分口径。", "",
        f"主比较 AC−AB：9家族宏平均差 {p['macro_delta']*100:+.4f} 个百分点，配对95%区间 "
        f"[{p['macro_ci95'][0]*100:+.4f}, {p['macro_ci95'][1]*100:+.4f}]；"
        f"微平均差 {p['micro_delta']*100:+.4f} 个百分点。",
        f"先对种子取均值后，逐请求胜/平/负为 {p['wins']}/{p['ties']}/{p['losses']}。", "",
        "|组别|覆盖家族宏EM %|微EM %|", "|---|---:|---:|"]
    for m in METHODS:
        report.append(f"|{m}|{totals[m]['macro']*100:.4f}|{totals[m]['micro']*100:.4f}|")
    report += ["", "|家族|请求数|AB EM %|AC EM %|差值 pp|95%区间 pp|",
               "|---|---:|---:|---:|---:|---|"]
    for r in family_rows:
        report.append(f"|{r['family']}|{r['n']}|{r['ab']:.2f}|{r['ac']:.2f}|{r['delta_pp']:+.2f}|"
                      f"[{r['ci_lower_pp']:+.2f}, {r['ci_upper_pp']:+.2f}]|")
    report += ["",
        f"单 adapter C−B 的家族宏平均差为 {summary['single_delta_macro']*100:+.4f} pp。",
        "单 adapter 能力差异、任务/adapter 身份及非线性融合仍可能混杂，不能将组合差全部因果归于冗余。",
        "Choice 同分只控制估计相关性，不保证真实能力相等。best-single 组合收益是事后诊断，存在最大值选择偏差。",
        "重复种子不是独立请求；bootstrap按原任务内请求配对重采样5000次，家族内子集等权后家族等权。",
        "该队列包含10个锚点和51个adapter三元组；anchor_effects、triplet_effects和leave_one_anchor提供集中度敏感性。",
        "残差分桶仅作描述性分析；没有多重比较校正，也没有人工能力覆盖分层。",
        "本实验固定两个adapters和等权，不能证明动态数量、集合层面冗余或几何加权规则的效果。",
        "", "![配对结果](paired_motivation.png)", "",
        "原始生成在 generations/；request_seed_scores.csv 为逐请求逐种子评分，paired_request_scores.csv 为配对汇总。",
        "illustrative_examples.json 同时保留按固定规则挑出的成功、失败和平局示例，不替代总体结果。"]
    (OUT / "report.md").write_text("\n".join(report)+"\n")
    verify()
    save(OUT / "completion_audit.json",dict(passed=True,records=3672,requests=204,
        token_redecode=True,input_tokens_verified=True,pair_rng_verified=True,source_hashes_unchanged=True,
        original_scoring=True,protocol_sha256=protocol_hash,completed_unix=time.time()))
    products = [path for path in OUT.iterdir() if path.suffix in [".json",".csv",".md",".pdf",".png"]
                and path.name not in ["delivery_manifest.json","controller_status.json"]]
    save(OUT / "delivery_manifest.json",dict(files={f.name:sha(f) for f in products},
        generation_files=manifests,completed_unix=time.time()))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
