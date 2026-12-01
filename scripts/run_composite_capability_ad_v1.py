"""Add matched controls to the frozen linked-DBpedia motivation experiment."""

import argparse
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import time

import numpy as np

import run_composite_capability_v2 as original
from run_composite_capability_v2 import ROOT, read, save, sha


OUT = ROOT / "reports/composite_capability_ad_v1"
METRICS = ("lookup", "category", "joint", "format")


def geometry(panel, frozen):
    registry = read(original.REGISTRY)
    anchor, redundant, complement = (frozen["roles"][name] for name in "ABC")
    norms = np.load(original.NORMS)
    kernel = np.load(original.KERNEL)
    residual = 1 - kernel[anchor].astype(np.float64) ** 2
    threshold = panel["calibration"]
    candidates = {}
    for index, entry in enumerate(registry):
        if index in (anchor, redundant, complement):
            continue
        ratio = float(max(norms[index], norms[complement]) / min(norms[index], norms[complement]))
        gap = abs(float(residual[index] - residual[complement]))
        if (residual[index] >= threshold["d_min_residual"] and
                gap <= threshold["d_max_residual_gap_to_c"] and ratio <= threshold["d_max_norm_ratio"]):
            candidates[str(index)] = dict(asset=entry["asset_id"], residual_to_A=float(residual[index]),
                                          residual_gap_to_C=gap, norm=float(norms[index]), norm_ratio_to_C=ratio,
                                          signed_cosine_to_A=float(kernel[anchor, index]))
    return candidates


def prepare():
    if (OUT / "protocol.json").exists():
        verify()
        return
    panel = original.verify()
    frozen = read(original.OUT / "selection.json")
    assert read(original.OUT / "completion_audit.json")["passed"]
    assert set(frozen["arms"]) == {"A", "A+B", "A+C"}
    assert frozen["protocol_hash"] == sha(original.OUT / "protocol.json")
    assets = ["protocol.json", "selection.json", "calibration.json", "test.json",
              "calibration_gpu1.json", "calibration_gpu2.json", "capability_matrix.json",
              "composite_gpu1.json", "composite_gpu2.json", "completion_audit.json"]
    candidates = geometry(panel, frozen)
    old_modes = read(original.OUT / "capability_matrix.json")
    sources = [Path(__file__).resolve(), Path(__file__).with_name("queue_composite_capability_ad_v1.py").resolve(),
               Path(__file__).with_name("queue_composite_capability_v2.py").resolve()]
    paths = [original.OUT / f for f in assets] + sources
    dirs = [OUT, OUT / "calibration", OUT / "composite"]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
    save(OUT / "protocol.json", {
        "inference_image": panel["inference_image"],
        "fixed_roles": frozen["roles"],
        "candidates": candidates,
        "new_calibration_modes": [key for key in candidates if key not in old_modes],
        "generation": panel["generation"],
        "calibration": {
            "classification_ceiling_for_D_exclusive": panel["calibration"]["minimum_accuracy_required"],
            "classification_gap_from_C_min": panel["calibration"]["d_min_accuracy_gap_to_c"],
            "match_margin_each_goal_for_E_vs_B": 0.05,
            "maximum_norm_ratio_for_E_vs_B": panel["calibration"]["d_max_norm_ratio"],
            "D_rank": "min |lookup gap to C|; min norm ratio to C; min residual gap to C; registry order",
            "D_relative_fallback": "Only if strict D absent; requires >= 5pp worse category than C, "
            "and within 5pp of C on lookup; choose lowest category then D rank. Report separately as D_rel.",
            "E_rank": "Each goal within 5pp of B; min maximum goal gap; min sum of goal gaps; "
            "min norm ratio to B; min residual gap to C; registry order",
            "geometry": "Exhaustive prefilter over immutable 193-bank using V2 D thresholds. "
            "No ranking or inclusion uses V2 composite results. Same standalone prompts, scorer and seed.",
        },
        "analysis": "Reuse V2 A/A+B/A+C outputs with matching RNG starts and prompt tokens. Five thousand paired "
        "request-level bootstrap draws using the V2 seed. All intervals are nominal. A+C vs A+D estimates "
        "the matched ability contrast; A+E vs A+B estimates the matched geometry contrast. "
        "D vs B is descriptive, not a geometry-only contrast. A pretested composite cohort and whole-adapter "
        "swaps do not identify causal main effects or the interaction.",
        "files": {str(p.relative_to(ROOT)): sha(p) for p in paths},
    })


def verify():
    original.verify()
    protocol = read(OUT / "protocol.json")
    for name, value in protocol["files"].items():
        assert sha(ROOT / name) == value, name
    return protocol


def select_controls(protocol, matrix, frozen):
    settings = protocol["calibration"]
    candidates = protocol["candidates"]
    anchor, redundant, complement = (str(frozen["roles"][name]) for name in "ABC")
    c_goal = matrix[complement]
    b_goal = matrix[redundant]
    contenders = {name: [] for name in ("D", "D_rel", "E")}
    detail = {}
    for index, geo in candidates.items():
        goal = matrix[index]
        c_lookup_gap = abs(goal["RECORD"] - c_goal["RECORD"])
        c_category_advantage = c_goal["CATEGORY"] - goal["CATEGORY"]
        b_gaps = [abs(goal[field] - b_goal[field]) for field in original.FIELDS]
        b_norm = frozen["effective_norm"]["B"]
        b_norm_ratio = max(geo["norm"], b_norm) / min(geo["norm"], b_norm)
        rank = (c_lookup_gap, geo["norm_ratio_to_C"], geo["residual_gap_to_C"], int(index))
        d_ok = (goal["CATEGORY"] < settings["classification_ceiling_for_D_exclusive"]
                and c_category_advantage >= settings["classification_gap_from_C_min"])
        relative_ok = (c_lookup_gap <= 0.05 and
                       c_category_advantage >= settings["classification_gap_from_C_min"])
        e_ok = (max(b_gaps) <= settings["match_margin_each_goal_for_E_vs_B"] and
                b_norm_ratio <= settings["maximum_norm_ratio_for_E_vs_B"])
        if d_ok:
            contenders["D"].append(rank)
        if relative_ok:
            contenders["D_rel"].append((goal["CATEGORY"], *rank))
        if e_ok:
            contenders["E"].append((max(b_gaps), sum(b_gaps), b_norm_ratio, geo["residual_gap_to_C"], int(index)))
        detail[index] = {**geo, "capability": goal, "D": d_ok, "D_rel": relative_ok, "E": e_ok,
                         "lookup_gap_to_C": c_lookup_gap, "category_gap_from_C": c_category_advantage,
                         "max_goal_gap_to_B": max(b_gaps), "norm_ratio_to_B": b_norm_ratio}
    labels = ("D", "E") if contenders["D"] else ("D_rel", "E")
    selected = {label: min(contenders[label])[-1] for label in labels if contenders[label]}
    return {
        "roles": selected,
        "arms": {f"A+{label}": sorted([int(anchor), value]) for label, value in selected.items()},
        "details": {label: detail[str(value)] for label, value in selected.items()},
        "eligible_counts": {label: len(rows) for label, rows in contenders.items()},
        "all_candidates": detail,
    }


def select(protocol, tokenizer):
    matrix = read(original.OUT / "capability_matrix.json")
    frozen = read(original.OUT / "selection.json")
    calibration = read(original.OUT / "calibration.json")
    new_modes = protocol["new_calibration_modes"]
    total = {mode: {goal: [] for goal in original.FIELDS} for mode in new_modes}
    hashes = {}
    for gpu in (1, 2):
        path = OUT / f"calibration_gpu{gpu}.json"
        by_id = {item["id"]: item for item in calibration[gpu - 1::2]}
        seen = set()
        hashes[str(gpu)] = sha(path)
        for row in read(path):
            mode, item_id = row["mode"], row["id"]
            key = mode, item_id
            assert key not in seen and row["seed"] == 0 and row["indices"] == [int(mode)]
            scores, _ = audit_row(row, by_id[item_id], tokenizer, gpu, sha(OUT / "protocol.json"))
            goal, = by_id[item_id]["goals"]
            total[mode][goal].append(scores[goal])
            seen.add(key)
        assert seen == {(mode, item_id) for mode in new_modes for item_id in by_id}
    for mode, scores in total.items():
        assert all(len(values) == original.CAL_PER_GOAL for values in scores.values())
        matrix[mode] = {goal: float(np.mean(values)) for goal, values in scores.items()}
    result = select_controls(protocol, matrix, frozen)
    result.update(calibration_hashes=hashes, protocol_sha256=sha(OUT / "protocol.json"))
    save(OUT / "selection.json", result)


def audit_row(row, item, tokenizer, gpu, protocol_hash, expected_hash=None):
    text = tokenizer.decode(row["tokens"], skip_special_tokens=True)
    scores, valid = original.score(item, text)
    assert row["id"] == item["id"] and row["gpu"] == gpu and row["protocol_hash"] == protocol_hash
    assert row["continuation"] == text and row["scores"] == scores and row["valid_format"] == valid
    assert 1 <= len(row["tokens"]) <= original.MAX_NEW
    assert row["rng_seed"] == original.rng_seed(item["id"], row["seed"])
    assert row["weights"] == [1 / len(row["indices"])] * len(row["indices"])
    if expected_hash is None:
        ids = tokenizer(item["prompt"], return_tensors="np").input_ids
        assert row["n_input"] == ids.shape[1]
        expected_hash = hashlib.sha256(ids.tobytes()).hexdigest()
    assert row["input_ids_sha256"] == expected_hash
    return scores, valid


def make_generate(runtime, protocol, gpu):
    import torch

    protocol_hash = sha(OUT / "protocol.json")
    tokenizer = runtime.tokenizer
    config = protocol["generation"]
    assert runtime.model.generation_config.eos_token_id == config["eos_token_id"]

    def generate(item, indices, mode, seed, ids, input_hash):
        weights = [1 / len(indices)] * len(indices)
        runtime.activate(indices, weights, fusion=False)
        runtime.check_activation(indices, weights)
        seed_value = original.rng_seed(item["id"], seed)
        torch.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        states = (torch.get_rng_state(), torch.cuda.get_rng_state())
        start = [hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest() for state in states]
        with torch.inference_mode():
            output = runtime.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=config["max_new_tokens"],
                do_sample=config["do_sample"], temperature=config["temperature"], top_p=config["top_p"],
                top_k=config["top_k"], pad_token_id=tokenizer.pad_token_id,
                tokenizer=tokenizer, stop_strings=config["stop_strings"],
            )
        tokens = output[0, ids.shape[1]:].tolist()
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        scores, valid = original.score(item, text)
        runtime.check_activation(indices, weights)
        return dict(id=item["id"], mode=mode, seed=seed, rng_seed=seed_value, rng_start=start,
                    gpu=gpu, indices=indices, weights=weights, tokens=tokens, continuation=text,
                    scores=scores, valid_format=valid, n_input=int(ids.shape[1]), input_ids_sha256=input_hash,
                    protocol_hash=protocol_hash)

    return generate


def worker(shard):
    import torch
    from logo193_bf16_runtime import Runtime193

    protocol = verify()
    gpu = shard + 1
    assert os.environ["JEV_PHYSICAL_GPU"] == str(gpu) and torch.cuda.device_count() == 1
    status_path = OUT / f"status_gpu{gpu}.json"
    with (OUT / f"worker_gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(status_path, {"stage": "loading", "gpu": gpu})
        runtime = Runtime193()
        runtime.hook.remove()
        runtime.hidden = None
        tokenizer = runtime.tokenizer
        generate = make_generate(runtime, protocol, gpu)
        tests = read(original.OUT / "test.json")
        old = read(original.OUT / f"composite_gpu{gpu}.json")
        references = {(r["id"], r["seed"]): r for r in old if r["mode"] == "A+B"}

        def encode(item):
            tensor = tokenizer(item["prompt"], return_tensors="pt", truncation=False).input_ids
            assert 1 <= tensor.shape[1] <= 2048
            return tensor.cuda(), hashlib.sha256(tensor.numpy().tobytes()).hexdigest()

        def check_pair(row, reference):
            assert row["rng_start"] == reference["rng_start"] and row["rng_seed"] == reference["rng_seed"]
            assert row["input_ids_sha256"] == reference["input_ids_sha256"] and row["n_input"] == reference["n_input"]

        for item in tests[shard:shard + 4:2]:
            for seed in (0, 1):
                reference = references[item["id"], seed]
                replay = generate(item, reference["indices"], reference["mode"], seed, *encode(item))
                check_pair(replay, reference)
                assert replay["tokens"] == reference["tokens"], (item["id"], seed)
        save(OUT / f"preflight_gpu{gpu}.json", {"passed": True, "exact_v2_token_replays": 4})

        def stage(name, items, arms, seeds):
            jobs = items[shard::2]
            results = []
            for count, item in enumerate(jobs, 1):
                if (OUT / "stop_requested.json").exists():
                    raise RuntimeError("Experiment stop requested")
                path = OUT / name / (item["id"] + ".json")
                if path.exists():
                    scores = read(path)
                else:
                    ids, input_hash = encode(item) if arms else (None, None)
                    scores = [generate(item, indices, arm, seed, ids, input_hash)
                              for seed in seeds for arm, indices in arms.items()]
                    save(path, scores)
                assert len(scores) == len(arms) * len(seeds)
                assert {(row["mode"], row["seed"]) for row in scores} == {(m, s) for m in arms for s in seeds}
                for row in scores:
                    assert row["indices"] == arms[row["mode"]]
                    if name == "composite":
                        check_pair(row, references[item["id"], row["seed"]])
                results.extend(scores)
                save(status_path, {"stage": name, "gpu": gpu, "requests_done": count,
                                   "requests_total": len(jobs), "generations_done": len(results),
                                   "generations_total": len(jobs) * len(arms) * len(seeds)})
            save(OUT / f"{name}_gpu{gpu}.json", results)

        def wait_for(path):
            while not path.exists():
                if (OUT / "stop_requested.json").exists() or (OUT / f"failure_gpu{3 - gpu}.json").exists():
                    raise RuntimeError("Experiment stop or peer failure")
                time.sleep(3)

        stage("calibration", read(original.OUT / "calibration.json"),
              {mode: [int(mode)] for mode in protocol["new_calibration_modes"]}, [0])
        save(status_path, {"stage": "waiting_for_selection", "gpu": gpu})
        if shard == 0:
            wait_for(OUT / "calibration_gpu2.json")
            select(protocol, tokenizer)
        wait_for(OUT / "selection.json")
        selection = read(OUT / "selection.json")
        assert selection["protocol_sha256"] == sha(OUT / "protocol.json")
        for device, value in selection["calibration_hashes"].items():
            assert sha(OUT / f"calibration_gpu{device}.json") == value
        stage("composite", tests, selection["arms"], protocol["generation"]["seeds"])
        if shard == 0:
            wait_for(OUT / "composite_gpu2.json")
            analyze(protocol, selection, tokenizer)
        save(status_path, {"stage": "complete", "gpu": gpu})


def contrasts(table):
    count = len(table["A"])
    samples = np.random.default_rng(original.rng_seed("bootstrap")).integers(0, count, (5000, count))
    pairs = [("A+C", "A+B"), ("A+C", "A")]
    for control in ("A+D", "A+D_rel", "A+E"):
        if control in table:
            pairs.extend([("A+C", control), (control, "A+B"), (control, "A")])
    comparisons = {}
    for left, right in pairs:
        diff = table[left] - table[right]
        bounds = np.percentile(diff[samples].mean(axis=1), [2.5, 97.5], axis=0)
        comparisons[f"{left} vs {right}"] = {
            metric: dict(delta=float(diff[:, col].mean()), ci95=bounds[:, col].tolist())
            for col, metric in enumerate(METRICS)}
    return comparisons


def analyze(protocol, selection, tokenizer):
    frozen = read(original.OUT / "selection.json")
    tests = read(original.OUT / "test.json")
    arms = {**frozen["arms"], **selection["arms"]}
    seeds = protocol["generation"]["seeds"]
    results, csv_rows = {}, []
    for gpu in (1, 2):
        by_id = {item["id"]: item for item in tests[gpu - 1::2]}
        hashes = {key: hashlib.sha256(tokenizer(item["prompt"], return_tensors="np").input_ids.tobytes()).hexdigest()
                  for key, item in by_id.items()}
        for directory, expected_arms in [(original.OUT, frozen["arms"]), (OUT, selection["arms"])]:
            protocol_hash = sha(directory / "protocol.json")
            for row in read(directory / f"composite_gpu{gpu}.json"):
                item = by_id[row["id"]]
                arm, seed = row["mode"], row["seed"]
                key = item["id"], arm, seed
                assert key not in results and seed in seeds and row["indices"] == expected_arms[arm]
                scores, valid = audit_row(row, item, tokenizer, gpu, protocol_hash, hashes[item["id"]])
                values = [scores["RECORD"], scores["CATEGORY"], scores["RECORD"] * scores["CATEGORY"], valid]
                results[key] = (values, tuple(row["rng_start"]))
                csv_rows.append({"request": item["id"], "arm": arm, "seed": seed, **dict(zip(METRICS, values))})
    assert len(results) == len(tests) * len(arms) * len(seeds)
    for item in tests:
        for seed in seeds:
            assert len({results[item["id"], arm, seed][1] for arm in arms}) == 1
    table = {arm: np.array([[results[item["id"], arm, seed][0] for seed in seeds]
                            for item in tests]).mean(axis=1) for arm in arms}
    performance = {arm: dict(zip(METRICS, values.mean(axis=0).tolist())) for arm, values in table.items()}
    comparisons = contrasts(table)
    baseline = read(original.OUT / "summary.json")
    for arm in frozen["arms"]:
        for metric in METRICS:
            assert np.isclose(performance[arm][metric], baseline["performance"][arm][metric])
    with (OUT / "paired_seed_scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report = ["# 复合请求的匹配对照补跑", "",
              f"原有 {len(tests)} 条复合请求和种子不变。对全池中 {len(protocol['candidates'])} 个几何合格候选"
              "使用独立单项样本筛选；没有按复合成绩挑选新增 Adapter。", "",
              "| 角色 | Adapter | 单项定位 | 单项分类 | 相对 A 的残差 | 更新范数 |",
              "|---|---|---:|---:|---:|---:|"]
    for label, asset in frozen["adapters"].items():
        score = frozen["capability"][label]
        residual = frozen["residual_to_A"].get(label, 0)
        report.append(f"| {label} | {asset} | {score['RECORD']:.2%} | {score['CATEGORY']:.2%} | "
                      f"{residual:.4f} | {frozen['effective_norm'][label]:.4f} |")
    for label, detail in selection["details"].items():
        score = detail["capability"]
        report.append(f"| {label} | {detail['asset']} | {score['RECORD']:.2%} | {score['CATEGORY']:.2%} | "
                      f"{detail['residual_to_A']:.4f} | {detail['norm']:.4f} |")
    if "D" not in selection["roles"]:
        report.extend(["", "没有严格 D；若有 D_rel，它只满足相对 C 较弱的条件，不代表缺乏分类能力。"])
    if "E" not in selection["roles"]:
        report.extend(["", "没有通过双目标能力匹配的 E；不能把 D 与 B 的差异归为几何收益。"])
    report.extend(["", "| 组别 | 联合成功 | 定位记录 | 主题分类 | 格式有效 |", "|---|---:|---:|---:|---:|"])
    for arm, values in performance.items():
        report.append("| " + " | ".join([arm, *(f"{values[m]:.2%}" for m in ("joint", "lookup", "category", "format"))]) + " |")
    report.extend(["", "| 配对对比 | 联合差值（95% CI） | 定位差值（95% CI） | 分类差值（95% CI） |", "|---|---:|---:|---:|"])
    for name, values in comparisons.items():
        cells = []
        for metric in ("joint", "lookup", "category"):
            row = values[metric]
            low, high = [x * 100 for x in row["ci95"]]
            cells.append(f"{row['delta'] * 100:+.2f} [{low:+.2f}, {high:+.2f}]")
        report.append("| " + " | ".join([name, *cells]) + " |")
    report.extend(["", "差值以百分点计；先在每条请求内平均随机种子，再按请求做 5,000 次配对 bootstrap。",
                   "A+C 对 A+D 估计相近更新残差和范数下的能力差异；A+E 对 A+B 估计两项单独能力相近时的更新几何差异。"
                   "A+D 对 A+B 不是单因素比较。匹配不能消除完整 Adapter 的其他差异或识别两因素交互；"
                   "此为既有复合测试集上的事后补充，不是新的独立复现。"])
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    save(OUT / "summary.json", {"requests": len(tests), "control_selection": selection, "performance": performance,
                                "paired_comparisons": comparisons, "updated_protocol_sha256": sha(OUT / "protocol.json")})
    save(OUT / "completion_audit.json", {"passed": True, "strict_D_selected": "D" in selection["roles"],
              "geometry_control_E_selected": "E" in selection["roles"], "new_arms": list(selection["arms"]),
              "reused_generation_records": len(tests) * len(seeds) * len(frozen["arms"]),
              "new_generation_records": len(tests) * len(seeds) * len(selection["arms"]),
              "new_calibration_records": len(protocol["new_calibration_modes"]) * 2 * original.CAL_PER_GOAL,
              "paired_rng_verified": True, "tokens_redecoded": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "worker"])
    parser.add_argument("--shard", type=int, choices=[0, 1])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        if args.shard is None:
            parser.error("worker requires --shard")
        try:
            worker(args.shard)
        except Exception:
            import traceback
            save(OUT / f"failure_gpu{args.shard + 1}.json", {"traceback": traceback.format_exc()})
            raise
