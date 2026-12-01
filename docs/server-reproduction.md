# 资产迁移与复现

## 传到新服务器的文件

| 资产 | 获取方式 | 用途 |
| --- | --- | --- |
| Llama-3.1-8B、193 LoRA、Flash v1.2 | 按 [固定 revision 和 SHA-256 清单](../configs/divermix_assets.json)下载。如果两台机器共享原数据盘，可用 `divermix_assets.py link` 指向源目录 | 模型推理 |
| `subset1200.jsonl`、`full20.jsonl` | 在原机执行 [benchmark 转换](../README.md#跑-20-家族评测)，通过实验机共享盘或获授权的文件传输路径复制到新机的 `runs/` | 便携入口评分 |
| `reports/parameter_dpp_v1/` 下的参数核、范数、清单、协议和校验摘要，以及冻结 Choice 描述卡 | 随仓库提供，启动时校验清单和核 | 193 专家固定池 |
| 既有生成、逐请求 RNG、历史基线和长程缓存 | 从实验归档复制到独立历史工作区，保持原有相对路径 | 按原协议复跑、配对比较或续跑 |

用共享目录迁移已验证镜像时，可在源机导出如下镜像，再在目标机执行 `docker load -i`。

```bash
docker save -o divermix-original-images.tar \
  jev-flash12-fla-only:0.5.2-cc \
  jev-logo-baselines:reconstructed \
  jev-logo-analysis:reconstructed
```

在便携命令中，已验证的历史镜像可替代新构建镜像。历史 Flash 镜像有预设入口，传入 `--entrypoint python` 后用镜像名接脚本及参数。运行公开下载资产时，校验所有文件成功后再启动；同一个 Llama 目录同时提供分词器给 Jev 路由。

## 历史协议和补充实验

`run_jev_frozen_full20_v3.py` 和 `flash12_t175_fla_full20_v1.py` 是保留的冻结源码。它们依赖原始协议里的文件哈希、旧报告、绝对容器挂载位置、指定镜像和 GPU 约定。移植时先把原工作区的归档复制到独立目录，匹配原工作区布局，再从原 `protocol.json` 的 `source_sha256`、`files`、`baseline_manifest.json` 和 `protected_sources.json` 核对资产。Jev 的原始比较来自 `reports/logo193_amazon2k20_bf16` 和 `reports/logo193_new4_dbpedia2k_gpu2`，以及相应的数据协议。Flash 还需要原生全量的准备文件与 `reports/flash12_fla_only_v1/quality1200` 的验证和复用缓存。复制已完成工作区会复用相同缓存，做独立实验应为路线、生成和结果配置新目录。

仓库保留冗余注入、复合能力、CodeXGLUE 和若干被历史入口引用的消融源码。各原始入口依赖本机实验资产，需按实验归档恢复。动态 Registry 在进程内维护版本快照，可用 `AdapterRegistry.from_frozen_pool()` 初始化，随后调用 `register(adapter_path, expert_card)`、`unregister(expert_id)`。单次推理固定一个快照。进程重启后由调用方初始化池。

项目中的 LoGo EM 评分复用固定提交 `ef46b04198e8a7b54f526efdd4f6560aa68ad887` 的 `eval_single`。原文件和许可证位于 [vendor/LoGo](../vendor/LoGo)。
