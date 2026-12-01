# DiverMix

DiverMix 在兼容的 LoRA 专家池上执行免训练路由与组合。每条请求先用 Jev 或本地 Flash 对完整专家描述卡计算 Choice 概率，再用参数核 DPP 自适应选集，最后以 Kernel 条件新颖度计算融合权重，并在 BF16 Llama-3.1-8B 上生成。冻结配置使用 193 个 LoRA、`rho=16`、`eta=1`、`beta=0.95`、Kernel 权重温度 `0.75`。本地 Flash 的 Choice 温度为 `1.75`。

| 任务 | 入口 |
| --- | --- |
| 新机器上的 Choice、DPP、生成和评分 | [scripts/run_divermix.py](scripts/run_divermix.py) |
| 固定版本模型与 193 个 LoRA 的下载、校验和评测集转换 | [scripts/divermix_assets.py](scripts/divermix_assets.py) |
| 动态注册、注销和请求级快照 | [AdapterRegistry](scripts/divermix_adapter_registry.py)、[RegistryInference](scripts/divermix_registry_inference.py) |
| 参数核、DPP 和融合系数 | [构核](scripts/run_parameter_dpp_v1.py)、[选择](scripts/parameter_dpp_quality_floor.py)、[权重](scripts/kernel_weight_temperature.py) |
| 冻结论文主实验 | [Jev 全量](scripts/run_jev_frozen_full20_v3.py)、[Flash FLA 全量](scripts/flash12_t175_fla_full20_v1.py) |
| 补充实验源代码 | [冗余动机](scripts/run_redundancy_motivation_v1.py)、[复合能力](scripts/run_composite_capability_v2.py)、[CodeXGLUE](scripts/codexglue_table2.py) |

### 在第二台服务器运行

仓库可直接克隆。需要从新服务器推送改动时，请使用具备写权限的 GitHub 账号，通过 HTTPS 登录或配置 SSH 密钥。

```bash
git clone https://github.com/huangshd26/DiverMix.git
cd DiverMix
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 huggingface_hub==0.36.2
OPENBLAS_NUM_THREADS=1 python scripts/run_divermix.py smoke
```

使用 Docker 和 NVIDIA Container Toolkit 启动推理。在构建两个镜像后，可按顺序使用同一张 BF16 GPU。原评测使用单张 RTX 3090 24 GiB，运行完整 193 专家描述卡时请为长输入留出显存。

```bash
docker build -f docker/Dockerfile.divermix-generation -t divermix-generation .
docker build -f docker/Dockerfile.divermix-flash -t divermix-flash .
hf auth login
OPENBLAS_NUM_THREADS=1 python scripts/divermix_assets.py download llama adapters flash
```

`hf auth login` 使用具有 [Llama-3.1-8B 访问权限](https://huggingface.co/meta-llama/Llama-3.1-8B)的账号。若服务器已能访问原工作区的文件，改用 `python scripts/divermix_assets.py link llama adapters flash --source /path/to/Jev-lorarouter`。源目录内的 Flash 资产来自已解压的 `cache/flash12_t175_full20_weights_v1`。也可把资产复制到 [固定路径](configs/divermix_assets.json)后执行 `check llama adapters flash`。三组文件合计约 28 GiB，以实际下载大小为准。

用一条请求检查端到端流程。把 `gpu` 改成新服务器上分配给实验的 GPU 编号。每次独立实验使用自己的 `--run` 目录。

```bash
mkdir -p runs
printf '%s\n' '{"request_id":"demo-1","request":"Classify the news as World, Sports, Business, or Sci/Tech. A tennis player won the Wimbledon final. Answer with the category only."}' > runs/demo.jsonl

gpu=0
asset_mount=()
# 使用 link 模式时，取消下两行的注释并填入源目录。
# source_dir=$(realpath /path/to/Jev-lorarouter)
# asset_mount=(-v "$source_dir:$source_dir:ro")
container() {
  docker run --rm --gpus "device=$gpu" --user "$(id -u):$(id -g)" \
    -e HF_HOME=/tmp/hf -e TRITON_CACHE_DIR=/tmp/triton \
    -v "$PWD:/workspace" "${asset_mount[@]}" -w /workspace "$@"
}
container divermix-flash python scripts/run_divermix.py route \
  --backend flash-fla --input runs/demo.jsonl --run runs/demo-flash
container divermix-generation python scripts/run_divermix.py generate \
  --backend flash-fla --input runs/demo.jsonl --run runs/demo-flash --greedy
python scripts/run_divermix.py export \
  --backend flash-fla --input runs/demo.jsonl --run runs/demo-flash
```

结果在该 run 的 `predictions.jsonl` 与 `summary.json`。相同命令重启会沿用 SQLite 中已提交的 route 和生成记录。修改输入、路由后端或生成设置时使用新目录。 `flash-native` 可在同一 Flash 镜像中运行参考实现。若选择 `jev`，只需准备 Llama 和 LoRA 资产，在环境中提供 `OPENROUTER_API_KEY`，以生成镜像执行 route 时向容器传入 `-e OPENROUTER_API_KEY`。Jev 路由将请求文本发给 OpenRouter，并按供应商计费。

### 跑 20 家族评测

从已有的冻结 `data/jev_benchmarks/replaced20_v3/subset1200` 或 `full20` 目录生成输入，或直接复制已转换的 JSONL。输入覆盖 24 个子集。评测以子集 EM、家族内子集等权、20 家族等权计算宏平均。

```bash
python scripts/divermix_assets.py benchmark /path/to/frozen/subset1200 runs/subset1200.jsonl
python scripts/divermix_assets.py benchmark /path/to/frozen/full20 runs/full20.jsonl
```

将上面的端到端命令中的输入换成相应 JSONL，并给每个实验设置单独的 `--run`。正式评测省略 `--greedy`，默认 `--seed 0`，可用其他 seed 开独立目录。便携入口为每条请求派生固定种子。历史论文主实验使用逐请求对齐原 Base 的 CUDA RNG、四组历史基线，以及原镜像的审计和恢复流程。需要复现既有数值时按 [迁移与复现说明](docs/server-reproduction.md)准备原协议资产和镜像。

[方法公式](docs/divermix_complete_method.md) · [Jev 主实验](docs/jev_frozen_full20_v3_experiment.md) · [Flash 全量对照](reports/flash12_t175_fla_full20_v1/report.md)
