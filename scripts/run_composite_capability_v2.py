"""Frozen two-stage capability control on independent linked DBpedia requests."""

import argparse
from collections import defaultdict
import csv
import fcntl
import hashlib
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from run_redundancy_motivation_v1 import ROOT, digest, read, save, sha


OUT = ROOT / "reports/composite_capability_v2"
REGISTRY = ROOT / "reports/parameter_dpp_v1/adapter_registry.json"
POOL = ROOT / "reports/logo193_12family_bbh8/pool.json"
KERNEL = REGISTRY.with_name("parameter_kernel.npy")
NORMS = REGISTRY.with_name("parameter_norms.npy")
SPLIT = ROOT / "data/jev_benchmarks/replaced20_v3/dbpedia2000_sampling.json"
PRIOR = ROOT / "reports/redundancy_motivation_v1/protocol.json"
QA = [0, 3, 5, 8, 10, 13]
CATEGORY = [39, 40, 41, 42]
CONTROL = [15, 19, 21, 71, 74, 126]
CAL_MODES = ["base"] + [str(i) for i in QA + CATEGORY + CONTROL]
FIELDS = ("RECORD", "CATEGORY")
CATEGORIES = ["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder",
              "MeanOfTransportation", "Building", "NaturalPlace", "Village", "Animal",
              "Plant", "Album", "Film", "WrittenWork"]
CATEGORY_OPTIONS = ", ".join(CATEGORIES)
CAL_PER_GOAL = 42
TEST_COUNT = 112
MAX_NEW = 32


def rng_seed(*parts):
    return int(digest(["composite-capability-v2", *parts])[:8], 16)


def normalize(text):
    return " ".join(text.split()).casefold()


def choose_records(split):
    import json
    source = ROOT / split["source_file"]
    assert sha(source) == split["source_sha256"]
    selected = set(split["selected_source_indices"])
    seen, all_records = set(), []
    with source.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            label = row["completion"]
            parts = re.search(r"(?s)\nTitle: (.*?)\nArticle:\s*(.*)\Z", row["context"])
            assert parts and label in CATEGORIES, (i, label)
            title, article = [" ".join(t.split()) for t in parts.groups()]
            key = digest(normalize(title + " " + article))
            if i in selected:
                seen.add(key)
            if 100 <= len(article) <= 1000 and len(title) <= 100:
                all_records.append(dict(title=title, article=article, category=label, source_index=i, text_hash=key))
    population = {label: [] for label in CATEGORIES}
    for row in sorted(all_records, key=lambda r: digest(["new-dbpedia", r["text_hash"]])):
        if row["text_hash"] in seen:
            continue
        seen.add(row["text_hash"])
        population[row["category"]].append(row)
    return population


def linked_item(rid, documents, target, composite):
    randomizer = random.Random(rng_seed("metadata", rid))
    codes = [f"K{i}" for i in randomizer.sample(range(100, 1000), 2)]
    inputs = "\n\n".join(
        f"Record {name} | Key {codes[i]}\nTitle: {row['title']}\n{row['article']}"
        for i, (name, row) in enumerate(zip(("A", "B"), documents))
    )
    label = ("A", "B")[target]
    goals = ["RECORD"]
    expected = {"RECORD": label}
    fmt = "RECORD: A or B"
    demo = "Example: if key K007 is on record B, write:\nRECORD: B"
    instruction = "Find the record with the requested key."
    if composite:
        goals.append("CATEGORY")
        expected["CATEGORY"] = documents[target]["category"]
        fmt += "\nCATEGORY: one listed category"
        demo += "\nCATEGORY: Company"
        instruction += " Then classify that same record, using its title and article."
        instruction += f"\nCategories: {CATEGORY_OPTIONS}."
    fmt += "\nEND"
    demo += "\nEND"
    prompt = (f"{instruction}\nUse the following field format:\n{fmt}\n\n{demo}\n\n"
              f"Requested key: {codes[target]}\n\n{inputs}\n\n"
              f"Requested key: {codes[target]}\nAnswer:\nRECORD:")
    return dict(id=rid, prompt=prompt, expected=expected, goals=goals, prefix="RECORD:",
                target_position=target, source_records=[r["source_index"] for r in documents],
                source_hashes=[r["text_hash"] for r in documents])


def build_linked(population, per_class, name, composite=False):
    items = []
    for j in range(per_class):
        for i, label in enumerate(CATEGORIES):
            distractor = CATEGORIES[(i + 1 + j) % len(CATEGORIES)]
            target = (j + i) % 2
            ordered = [population[label].pop(0), population[distractor].pop(0)]
            if target == 1:
                ordered.reverse()
            items.append(linked_item(f"{name}-{len(items):03}", ordered, target, composite))
    return items


def prepare():
    if (OUT / "protocol.json").exists():
        verify()
        return
    split = read(SPLIT)
    population = choose_records(split)
    cal = build_linked(population, CAL_PER_GOAL // len(CATEGORIES), "cal-id")
    for i in range(CAL_PER_GOAL):
        label = CATEGORIES[i % len(CATEGORIES)]
        doc = population[label].pop(0)
        cal.append(dict(id=f"cal-category-{i:03}", prompt=(
            f"Classify the record. Categories: {CATEGORY_OPTIONS}.\n"
            "Return one category on the CATEGORY line, followed by END on a new line.\n\n"
            "Example: A business that manufactures bicycles.\nCATEGORY: Company\nEND\n\n"
            f"Title: {doc['title']}\n{doc['article']}\nAnswer:\nCATEGORY:"
        ), expected={"CATEGORY": label}, goals=["CATEGORY"], prefix="CATEGORY:",
            source_records=[doc["source_index"]], source_hashes=[doc["text_hash"]]))
    test = build_linked(population, TEST_COUNT // len(CATEGORIES), "test", composite=True)
    all_hashes = [h for item in cal + test for h in item["source_hashes"]]
    assert len(set(all_hashes)) == len(all_hashes)
    assert all(item["prompt"].endswith(item["prefix"]) for item in cal + test)
    registry = read(REGISTRY)
    assert [r["expert_id"] for r in registry] == [r["expert_id"] for r in read(POOL)["experts"]]
    for name, data in [("calibration.json", cal), ("test.json", test)]:
        save(OUT / name, data)
    files = [SPLIT, ROOT / split["source_file"], REGISTRY, KERNEL, NORMS, POOL, PRIOR, Path(__file__).resolve(),
             ROOT / "scripts/logo193_bf16_runtime.py", ROOT / "scripts/logo_bf16_runtime.py",
             ROOT / "scripts/run_redundancy_motivation_v1.py"]
    save(OUT / "protocol.json", {
        "inference_image": read(PRIOR)["inference_image"],
        "data": "Source DBpedia 70k test pool with the 2,000 historical benchmark rows and their normalized exact duplicates excluded. Disjoint lookup, category, and composite documents; all 14 target classes and both target positions balanced in composite.",
        "counts": {"calibration_per_goal": CAL_PER_GOAL, "test": TEST_COUNT},
        "candidate_indices": {"qa": QA, "category": CATEGORY, "control": CONTROL},
        "calibration": {
            "seeds": [0], "minimum_accuracy_required": 0.75,
            "min_specialization_gap_c_minus_b": 0.05,
            "min_b_to_c_residual_gap": 0.10,
            "d_min_residual": 0.85, "d_max_residual_gap_to_c": 0.05, "d_max_norm_ratio": 1.25,
            "d_min_accuracy_gap_to_c": 0.05,
            "selection_order": "Among eligible triplets prefer C category advantage >= .05 over B; then max A+B lookup accuracy; then max C category; then max A-B abs cosine; then registry indices.",
            "d_selection_order": "Minimum norm ratio then minimum absolute residual gap then registry index.",
        },
        "generation": {"temperature": 0.6, "top_p": 0.9, "top_k": 50, "max_new_tokens": MAX_NEW,
                       "do_sample": True, "eos_token_id": 128001, "seeds": [0, 1, 2],
                       "stop_strings": ["\nEND"]},
        "scoring": "Append generation to provided field prefix. Score case-insensitively per field. Missing, invalid or duplicated fields are wrong. One period after an answer is accepted. Joint success requires both fields in the same generation.",
        "files": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "frozen_inputs": {name: sha(OUT / name) for name in ("calibration.json", "test.json")},
        "primary": "paired A+C minus A+B joint success. Mean over seeds within request. 5000 bootstrap resamples over requests; all arms and seeds paired.",
    })
    print(f"Prepared {len(cal)} calibration prompts and {len(test)} independent composite prompts", flush=True)


def verify():
    p = read(OUT / "protocol.json")
    for name, value in p["files"].items():
        assert sha(ROOT / name) == value, name
    for name, value in p["frozen_inputs"].items():
        assert sha(OUT / name) == value, name
    return p


def score(item, continuation):
    fields = defaultdict(list)
    for line in (item["prefix"] + continuation).splitlines():
        if line.strip() == "END":
            break
        match = re.fullmatch(r"\s*(RECORD|CATEGORY)\s*:\s*(.*?)\s*", line, re.I)
        if match:
            fields[match.group(1).upper()].append(
                "".join(match.group(2).removesuffix(".").split()).casefold())
    labels = {label.casefold() for label in CATEGORIES}
    accuracy = {goal: int(fields[goal] == [item["expected"][goal].casefold()])
                for goal in item["goals"]}
    syntax = all(len(fields[g]) == 1 and fields[g][0] in ({"a", "b"} if g == "RECORD" else labels)
        for g in item["goals"])
    return accuracy, int(syntax)


def select():
    p = verify()
    records = [row for shard in (0, 1) for row in read(OUT / f"calibration_gpu{shard + 1}.json")]
    matrix = {}
    for mode in CAL_MODES:
        matrix[mode] = {}
        for goal in FIELDS:
            rows = [r["scores"][goal] for r in records if r["mode"] == mode and goal in r["scores"]]
            assert len(rows) == CAL_PER_GOAL
            matrix[mode][goal] = float(np.mean(rows))
    k, norms = np.load(KERNEL), np.load(NORMS)
    threshold = p["calibration"]

    def accuracy(i, goal):
        return matrix[str(i)][goal]

    def residual(i, a):
        return 1 - float(k[a, i] ** 2)

    def ratio(i, c):
        return float(max(norms[i], norms[c]) / min(norms[i], norms[c]))

    triplets = []
    for a in QA:
        for b in QA:
            if a == b or min(accuracy(a, "RECORD"), accuracy(b, "RECORD")) < 0.75:
                continue
            if accuracy(a, "RECORD") < accuracy(b, "RECORD"):
                continue
            for c in CATEGORY:
                if accuracy(c, "CATEGORY") < 0.75 or residual(c, a) - residual(b, a) < 0.10:
                    continue
                gap = accuracy(c, "CATEGORY") - accuracy(b, "CATEGORY")
                rank = (gap < threshold["min_specialization_gap_c_minus_b"],
                        -accuracy(a, "RECORD") - accuracy(b, "RECORD"),
                        -accuracy(c, "CATEGORY"), -abs(float(k[a, b])), a, b, c)
                triplets.append(rank)
    save(OUT / "capability_matrix.json", matrix)
    if not triplets:
        save(OUT / "selection.json", {"status": "no qualified triplet", "matrix": matrix})
        return
    weak_gap, _, _, _, a, b, c = min(triplets)
    controls = []
    for d in CONTROL:
        residual_gap = abs(residual(d, a) - residual(c, a))
        if (accuracy(d, "CATEGORY") < 0.75 and accuracy(c, "CATEGORY") - accuracy(d, "CATEGORY") >= 0.05
                and residual(d, a) >= 0.85 and residual_gap <= 0.05 and ratio(d, c) <= 1.25):
            controls.append((ratio(d, c), residual_gap, d))
    d = min(controls)[-1] if controls else None
    roles = {"A": a, "B": b, "C": c, **({"D": d} if d is not None else {})}
    arms = {"A": [a], "A+B": sorted([a, b]), "A+C": sorted([a, c])}
    if d is not None:
        arms["A+D"] = sorted([a, d])
    registry = read(REGISTRY)
    save(OUT / "selection.json", {
        "status": "frozen", "arms": arms, "roles": roles,
        "adapters": {name: registry[i]["asset_id"] for name, i in roles.items()},
        "capability": {name: matrix[str(i)] for name, i in roles.items()},
        "specialization_gap_met": not weak_gap,
        "residual_to_A": {name: residual(i, a) for name, i in roles.items() if name != "A"},
        "effective_norm": {name: float(norms[i]) for name, i in roles.items()},
        "d_decision": "matched control" if controls else "no control met frozen ability and geometry criteria",
        "protocol_hash": sha(OUT / "protocol.json"),
        "calibration_files": {str(i): sha(OUT / f"calibration_gpu{i}.json") for i in (1, 2)},
    })


def worker(shard):
    import torch
    from logo193_bf16_runtime import Runtime193

    protocol = verify()
    gpu = shard + 1
    assert os.environ["JEV_PHYSICAL_GPU"] == str(gpu) and torch.cuda.device_count() == 1
    status_path = OUT / f"status_gpu{gpu}.json"
    lock = (OUT / f"worker_gpu{gpu}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save(status_path, {"stage": "loading", "gpu": gpu})
    runtime = Runtime193()
    runtime.hook.remove()
    runtime.hidden = None
    tokenizer = runtime.tokenizer
    config = protocol["generation"]
    assert runtime.model.generation_config.eos_token_id == config["eos_token_id"]
    protocol_hash = sha(OUT / "protocol.json")

    def state_hash(state):
        return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()

    def generate(item, indices, mode, seed):
        weights = [1 / len(indices)] * len(indices) if indices else []
        runtime.activate(indices, weights, fusion=False)
        runtime.check_activation(indices, weights)
        encoded = tokenizer(item["prompt"], return_tensors="pt", truncation=False).input_ids
        assert 1 <= encoded.shape[1] <= 2048
        ids = encoded.cuda()
        seed_value = rng_seed(item["id"], seed)
        torch.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        start_state = [state_hash(torch.get_rng_state()), state_hash(torch.cuda.get_rng_state())]
        with torch.inference_mode():
            output = runtime.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                do_sample=True, temperature=0.6, top_p=0.9, top_k=50,
                pad_token_id=tokenizer.pad_token_id, tokenizer=tokenizer, stop_strings=config["stop_strings"],
            )
        tokens = output[0, ids.shape[1]:].tolist()
        assert 1 <= len(tokens) <= MAX_NEW
        continuation = tokenizer.decode(tokens, skip_special_tokens=True)
        scores, valid = score(item, continuation)
        runtime.check_activation(indices, weights)
        return dict(id=item["id"], mode=mode, seed=seed, rng_seed=seed_value,
                    rng_start=start_state, gpu=gpu, indices=indices, weights=weights,
                    tokens=tokens, continuation=continuation, scores=scores, valid_format=valid,
                    n_input=int(ids.shape[1]), input_ids_sha256=hashlib.sha256(encoded.numpy().tobytes()).hexdigest(),
                    protocol_hash=protocol_hash)

    def stage(name, items, arms, seeds):
        result = []
        jobs = [row for pos, row in enumerate(items) if pos % 2 == shard]
        for pos, item in enumerate(jobs):
            if (OUT / "stop_requested.json").exists():
                raise RuntimeError("Experiment stop requested")
            path = OUT / name / (item["id"] + ".json")
            if path.exists():
                rec = read(path)
                assert {(r["mode"], r["seed"]) for r in rec} == {(a, s) for a in arms for s in seeds}
                for r in rec:
                    indices = arms[r["mode"]]
                    assert r["protocol_hash"] == protocol_hash and r["gpu"] == gpu and r["id"] == item["id"]
                    assert r["indices"] == indices and r["rng_seed"] == rng_seed(item["id"], r["seed"])
            else:
                rec = [generate(item, indices, mode, seed) for seed in seeds for mode, indices in arms.items()]
                save(path, rec)
            result.extend(rec)
            save(status_path, {"stage": name, "gpu": gpu, "requests_done": pos + 1,
                               "requests_total": len(jobs), "generations_done": len(result),
                               "generations_total": len(jobs) * len(arms) * len(seeds),
                               "updated_unix": time.time()})
        save(OUT / f"{name}_gpu{gpu}.json", result)

    def wait_for(path):
        while not path.exists():
            if (OUT / "stop_requested.json").exists():
                raise RuntimeError("Experiment stop requested")
            failure = OUT / f"failure_gpu{3 - gpu}.json"
            if failure.exists():
                raise RuntimeError(f"Peer failed: {failure}")
            time.sleep(3)

    cal = read(OUT / "calibration.json")
    first = cal[0]
    probe = generate(first, [QA[0]], "preflight", 0)
    generate(first, [], "preflight_base", 0)
    replay = generate(first, [QA[0]], "preflight", 0)
    assert replay["tokens"] == probe["tokens"] and replay["rng_start"] == probe["rng_start"]
    test_sizes = [len(tokenizer(item["prompt"]).input_ids) for item in cal + read(OUT / "test.json")]
    assert max(test_sizes) <= 2048
    save(OUT / f"preflight_gpu{gpu}.json", {"passed": True, "test_max_input_tokens": max(test_sizes),
         "packing": "Runtime193 activation checks per generation", "same_seed_replay_tokens": probe["tokens"]})
    stage("calibration", cal, {m: [] if m == "base" else [int(m)] for m in CAL_MODES}, [0])
    save(status_path, {"stage": "waiting_for_selection", "gpu": gpu})
    if shard == 0:
        wait_for(OUT / "calibration_gpu2.json")
        if not (OUT / "selection.json").exists():
            select()
    wait_for(OUT / "selection.json")
    frozen = read(OUT / "selection.json")
    if frozen["status"] != "frozen":
        save(status_path, {"stage": "no_qualified_triplet", "gpu": gpu})
        return
    assert frozen["protocol_hash"] == protocol_hash
    for i, value in frozen["calibration_files"].items():
        assert sha(OUT / f"calibration_gpu{i}.json") == value
    stage("composite", read(OUT / "test.json"), frozen["arms"], config["seeds"])
    if shard == 0:
        wait_for(OUT / "composite_gpu2.json")
        analyze(tokenizer)
    save(status_path, {"stage": "complete", "gpu": gpu})


def analyze(tokenizer):
    protocol = verify()
    frozen = read(OUT / "selection.json")
    tests = read(OUT / "test.json")
    cal = read(OUT / "calibration.json")
    arms = frozen["arms"]
    seeds = protocol["generation"]["seeds"]
    metrics = ["lookup", "category", "joint", "format"]
    audit_count = {}
    matrix = defaultdict(dict)
    by_seed = []
    counts = {"calibration": len(cal) * len(CAL_MODES),
              "composite": len(tests) * len(arms) * len(seeds)}
    for stage_name, items in [("calibration", cal), ("composite", tests)]:
        by_id = {r["id"]: r for r in items}
        record_keys = set()
        for gpu in (1, 2):
            records = read(OUT / f"{stage_name}_gpu{gpu}.json")
            for row in records:
                item = by_id[row["id"]]
                assert row["gpu"] == gpu and row["protocol_hash"] == sha(OUT / "protocol.json")
                assert (row["id"], row["mode"], row["seed"]) not in record_keys
                record_keys.add((row["id"], row["mode"], row["seed"]))
                text = tokenizer.decode(row["tokens"], skip_special_tokens=True)
                assert text == row["continuation"]
                independently_scored = score(item, text)
                assert independently_scored == (row["scores"], row["valid_format"])
                ids = tokenizer(item["prompt"], return_tensors="np").input_ids
                assert ids.shape[1] == row["n_input"]
                assert hashlib.sha256(ids.tobytes()).hexdigest() == row["input_ids_sha256"]
                assert row["rng_seed"] == rng_seed(item["id"], row["seed"])
                if stage_name == "composite":
                    assert row["indices"] == arms[row["mode"]]
                    assert row["weights"] == [1 / len(row["indices"])] * len(row["indices"])
                    y = row["scores"]
                    vals = [y["RECORD"], y["CATEGORY"], y["RECORD"] * y["CATEGORY"], row["valid_format"]]
                    matrix[item["id"]][row["mode"], row["seed"]] = (vals, row["rng_start"])
                    by_seed.append({"request": item["id"], "arm": row["mode"], "seed": row["seed"],
                                    **dict(zip(metrics, vals))})
        assert len(record_keys) == counts[stage_name]
        audit_count[stage_name] = len(record_keys)
    table = {}
    for arm in arms:
        table[arm] = np.array([[matrix[req["id"]][arm, seed][0] for seed in seeds]
                               for req in tests]).mean(axis=1)
    for req in tests:
        for seed in seeds:
            assert len({tuple(matrix[req["id"]][arm, seed][1]) for arm in arms}) == 1
    bootstrap = np.random.default_rng(rng_seed("bootstrap")).integers(0, len(tests), (5000, len(tests)))
    comparisons = {}
    for control in ("A+B", "A", "A+D"):
        if control not in arms:
            continue
        diffs = table["A+C"] - table[control]
        bounds = np.percentile(diffs[bootstrap].mean(axis=1), [2.5, 97.5], axis=0)
        comparisons["A+C vs " + control] = {
            metric: dict(delta=float(diffs[:, j].mean()), ci95=bounds[:, j].tolist())
            for j, metric in enumerate(metrics)
        }
    summary = {"status": "complete", "requests": len(tests), "records_audited": audit_count,
               "role_selection": frozen, "calibration_matrix": read(OUT / "capability_matrix.json"),
               "performance": {a: dict(zip(metrics, v.mean(axis=0).tolist())) for a, v in table.items()},
               "paired_comparisons": comparisons, "protocol_sha256": sha(OUT / "protocol.json"),
               "selection_sha256": sha(OUT / "selection.json")}
    with (OUT / "paired_seed_scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_seed[0]))
        writer.writeheader()
        writer.writerows(by_seed)
    report = [
        "# 独立复合请求上的能力对照", "",
        f"复合请求 {len(tests)} 条。每条请求先按键定位记录，再从 14 个类别中选择该记录的主题。"
        "两条候选记录的类别不同，来源文本与单项能力验证集分开。", "",
        "## 单项能力与选定 adapters", "",
        "| 角色 | Adapter | 定位记录 | 主题分类 | 相对 A 的更新残差 |", "|---|---|---:|---:|---:|",
    ]
    for label, asset in frozen["adapters"].items():
        skill = frozen["capability"][label]
        residual = frozen["residual_to_A"].get(label, 0)
        report.append(f"| {label} | {asset} | {skill['RECORD']:.2%} | {skill['CATEGORY']:.2%} | {residual:.4f} |")
    report += ["", f"预设的 C 对 B 分类能力差达到门槛：{frozen['specialization_gap_met']}。",
               f"D 对照选择结果：{frozen['d_decision']}。完整单项能力矩阵见 capability_matrix.json。",
               "", "## 复合请求", "", "| 组别 | 联合成功率 | 定位记录 | 主题分类 | 有效输出格式 |",
               "|---|---:|---:|---:|---:|"]
    for arm, values in summary["performance"].items():
        report.append(f"| {arm} | {values['joint']:.2%} | {values['lookup']:.2%} | "
                      f"{values['category']:.2%} | {values['format']:.2%} |")
    report += ["", "| 配对比较 | 联合差值及 95% CI（百分点） | 定位差值及 95% CI | 分类差值及 95% CI |",
               "|---|---:|---:|---:|"]
    for contrast, values in comparisons.items():
        cells = []
        for m in ("joint", "lookup", "category"):
            x = values[m]
            ci = [100 * v for v in x["ci95"]]
            cells.append(f"{100*x['delta']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        report.append("| " + " | ".join([contrast, *cells]) + " |")
    report += ["", "联合成功要求同一次生成中两个字段均正确。先按请求合并三次采样，再对请求进行 5,000 次配对 bootstrap。",
               "参考类别来自 DBpedia 官方测试池，排除了用于既有全量评测的 2,000 条及其规范化文本重复项。"
               "V1 的评论定位和情感分类先导因没有通过单项资格门槛而结束。V1 未生成复合请求结果。"
               "整条复合请求的 Choice 分数未用于筛选，结论适用于此任务构造、候选集合和解码设置。"]
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    save(OUT / "summary.json", summary)
    save(OUT / "completion_audit.json", {"passed": True, "records": audit_count, "frozen_protocol_verified": True,
                                        "paired_rng_verified": True, "tokens_redecoded": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "worker"])
    parser.add_argument("--shard", type=int, choices=[0, 1])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        try:
            worker(args.shard)
        except Exception:
            import traceback
            save(OUT / f"failure_gpu{args.shard + 1}.json", {"traceback": traceback.format_exc()})
            raise
