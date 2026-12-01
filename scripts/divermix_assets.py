"""Prepare or check the pinned external assets used by the portable runner."""
import argparse
import json
from pathlib import Path
import shutil

from jev_semantic_router import file_sha

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "reports/parameter_dpp_v1"
ASSETS = ROOT / "configs/divermix_assets.json"


def read(path):
    return json.loads(path.read_text())


def check(path, expected):
    if not path.is_file():
        raise ValueError(f"Missing asset: {path}")
    if file_sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def pool_geometry():
    import numpy as np

    audit = read(POOL / "kernel_validation.json")
    registry = POOL / "adapter_registry.json"
    check(registry, read(POOL / "protocol.json")["files"][registry.name])
    ids = [row["expert_id"] for row in read(registry)]
    question_dir = ROOT / "reports/jev_frozen_kernel075_full20_v3"
    question_file = question_dir / "question.json"
    check(question_file, read(question_dir / "api_protocol.json")["files"][question_file.name])
    question = read(question_file)
    kernel_file = POOL / "parameter_kernel.npy"
    check(kernel_file, audit["kernel_sha256"])
    kernel = np.load(kernel_file, allow_pickle=False)
    if (not audit["passed"] or len(ids) != 193 or kernel.shape != (193, 193)
            or ids != read(POOL / "parameter_kernel_meta.json")["adapter_ids"]
            or set(ids) != set(question["order"]["criteria"])):
        raise ValueError("Inconsistent frozen pool geometry")
    return ids, kernel, question


def asset_groups():
    manifest = read(ASSETS)
    adapters = manifest["adapters"]
    adapters["files"] = {}
    for row in read(POOL / "adapter_registry.json"):
        folder = Path(row["path"]).relative_to(adapters["directory"])
        adapters["files"][str(folder / "adapter_config.json")] = row["config_sha256"]
        adapters["files"][str(folder / "adapter_model.safetensors")] = row["asset_sha256"]
    return manifest


def prepare_assets(groups, command, source):
    selected = asset_groups()
    for name in groups:
        group = selected[name]
        target = ROOT / group["directory"]
        if command == "link":
            original = source / group.get("workspace_directory", group["directory"])
            if not original.is_dir():
                raise ValueError(f"Missing source directory: {original}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() and not target.is_symlink():
                target.symlink_to(original.resolve(), target_is_directory=True)
            elif target.resolve() != original.resolve():
                raise ValueError(f"Asset destination already in use: {target}")
        elif command == "download":
            from huggingface_hub import snapshot_download

            if target.is_symlink():
                raise ValueError(f"Download destination is a linked directory: {target}")
            snapshot_download(
                repo_id=group["repo"], revision=group["revision"], local_dir=target,
                allow_patterns=list(group["files"]),
            )
        for rel, expected in group["files"].items():
            check(target / rel, expected)
        print(f"{name}: {len(group['files'])} files verified")


def prepare_benchmark(source, output):
    protocol = read(source / "protocol.json")
    mapping = read(source / "mapping.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile

    count = 0
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for task in protocol["datasets"]:
                path = source / "inputs" / Path(*task.split(".", 1)) / "test.jsonl"
                check(path, protocol["data_sha256"][task])
                with path.open(encoding="utf-8") as rows:
                    for request_id, raw in zip(mapping[task], rows, strict=True):
                        row = json.loads(raw)
                        item = dict(request_id=request_id, request=row["context"], task=task,
                                    family=protocol["families"][task], completion=row["completion"])
                        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                        count += 1
            if count != protocol["total_per_method"]:
                raise ValueError(f"Invalid benchmark count: {count}")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Prepared {count} requests in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "download", "link"):
        sub = commands.add_parser(name)
        sub.add_argument("groups", nargs="+", choices=("llama", "adapters", "flash"))
        if name == "link":
            sub.add_argument("--source", type=Path, required=True)
    sub = commands.add_parser("benchmark")
    sub.add_argument("source", type=Path, help="Frozen full20/ or subset1200/ directory")
    sub.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "benchmark":
        prepare_benchmark(args.source, args.output)
    else:
        pool_geometry()
        prepare_assets(args.groups, args.command, getattr(args, "source", None))


if __name__ == "__main__":
    main()
