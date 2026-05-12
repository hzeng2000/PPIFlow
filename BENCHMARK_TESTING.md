# PPIFlow 端到端性能测试说明

本文档说明如何在原版仓库和 fork 优化仓库之间做 nanobody sample20 端到端延迟对比。

## 仓库路径

- 原版基线仓库：`/hzeng/prj/ppi_flow_series/raw/PPIFlow`
- fork 优化仓库：`/hzeng/prj/ppi_flow_series/hzeng/PPIFlow`

以下命令都假设使用现有环境：

```bash
source /hzeng/miniconda3/bin/activate ppiflow
```

也可以不激活环境，直接使用：

```bash
/hzeng/miniconda3/envs/ppiflow/bin/python
```

## 测试原则

- 不要开 profiler，包括 `torch.profiler`、`nsys`、`nvtx` 等。
- 输出目录建议放到 `/tmp`，避免污染仓库。
- 第一次运行可能触发 CUDA extension 或 Triton kernel 编译。需要看外部 wall time 时，先用 sample1 预热一次。
- 主要比较脚本输出的 `Sample finished in ... seconds`，这是更稳定的端到端采样时间。
- 可变长度 `CDRH3,9-21` 会随机抽长度，也可能出现 retry，所以单次 raw/fork 不一定完全同分布；固定长度更适合严格对比。

## 优化版环境变量

fork 优化仓库测试时显式打开这些优化：

```bash
export PPIFLOW_USE_CUDA_GRAPH_MODEL=1
export PPIFLOW_USE_TRITON_IPA=1
export PPIFLOW_USE_TRITON_ROT_UPDATE=1
export PPIFLOW_FUSE_ATTENTION_QKV=1
export PPIFLOW_FUSE_ATTENTION_QKVG=1
export PPIFLOW_USE_TRITON_TRI_ATTENTION=1
export PPIFLOW_FUSE_IPA_PROJECTIONS=1
export PPIFLOW_USE_TRITON_TRI_MUL_GATE=1
```

原版仓库不要设置这些环境变量。

## 可选预热

原版：

```bash
cd /hzeng/prj/ppi_flow_series/raw/PPIFlow
rm -rf /tmp/ppiflow_raw_warmup
CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 \
/hzeng/miniconda3/envs/ppiflow/bin/python tool/PPIFlow/sample_antibody_nanobody.py \
  --antigen_pdb example/target_and_framework_pdb/1IJZ_IL13.pdb \
  --framework_pdb example/target_and_framework_pdb/7eow_nanobody_framework.pdb \
  --antigen_chain C \
  --heavy_chain A \
  --specified_hotspots "C10,C13,C14,C100,C106,C107" \
  --cdr_length "CDRH1,8-8,CDRH2,8-8,CDRH3,15-15" \
  --samples_per_target 1 \
  --config tool/PPIFlow/configs/inference_nanobody.yaml \
  --model_weights /tos/hzeng/models/nanobody.ckpt \
  --output_dir /tmp/ppiflow_raw_warmup \
  --name IL13
```

fork 优化版：

```bash
cd /hzeng/prj/ppi_flow_series/hzeng/PPIFlow
rm -rf /tmp/ppiflow_fork_warmup
CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 \
PPIFLOW_USE_CUDA_GRAPH_MODEL=1 \
PPIFLOW_USE_TRITON_IPA=1 \
PPIFLOW_USE_TRITON_ROT_UPDATE=1 \
PPIFLOW_FUSE_ATTENTION_QKV=1 \
PPIFLOW_FUSE_ATTENTION_QKVG=1 \
PPIFLOW_USE_TRITON_TRI_ATTENTION=1 \
PPIFLOW_FUSE_IPA_PROJECTIONS=1 \
PPIFLOW_USE_TRITON_TRI_MUL_GATE=1 \
/hzeng/miniconda3/envs/ppiflow/bin/python tool/PPIFlow/sample_antibody_nanobody.py \
  --antigen_pdb example/target_and_framework_pdb/1IJZ_IL13.pdb \
  --framework_pdb example/target_and_framework_pdb/7eow_nanobody_framework.pdb \
  --antigen_chain C \
  --heavy_chain A \
  --specified_hotspots "C10,C13,C14,C100,C106,C107" \
  --cdr_length "CDRH1,8-8,CDRH2,8-8,CDRH3,15-15" \
  --samples_per_target 1 \
  --config tool/PPIFlow/configs/inference_nanobody.yaml \
  --model_weights /tos/hzeng/models/nanobody.ckpt \
  --output_dir /tmp/ppiflow_fork_warmup \
  --name IL13
```

## 固定长度 sample20 对比

固定 `CDRH3=15`，适合做严格性能对比。

原版：

```bash
cd /hzeng/prj/ppi_flow_series/raw/PPIFlow
rm -rf /tmp/ppiflow_raw_sample20_fixed
/usr/bin/time -f 'wall_seconds %e' -o /tmp/ppiflow_raw_sample20_fixed.time \
env CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 \
/hzeng/miniconda3/envs/ppiflow/bin/python tool/PPIFlow/sample_antibody_nanobody.py \
  --antigen_pdb example/target_and_framework_pdb/1IJZ_IL13.pdb \
  --framework_pdb example/target_and_framework_pdb/7eow_nanobody_framework.pdb \
  --antigen_chain C \
  --heavy_chain A \
  --specified_hotspots "C10,C13,C14,C100,C106,C107" \
  --cdr_length "CDRH1,8-8,CDRH2,8-8,CDRH3,15-15" \
  --samples_per_target 20 \
  --config tool/PPIFlow/configs/inference_nanobody.yaml \
  --model_weights /tos/hzeng/models/nanobody.ckpt \
  --output_dir /tmp/ppiflow_raw_sample20_fixed \
  --name IL13 2>&1 | tee /tmp/ppiflow_raw_sample20_fixed.log
```

fork 优化版：

```bash
cd /hzeng/prj/ppi_flow_series/hzeng/PPIFlow
rm -rf /tmp/ppiflow_fork_sample20_fixed
/usr/bin/time -f 'wall_seconds %e' -o /tmp/ppiflow_fork_sample20_fixed.time \
env CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 \
PPIFLOW_USE_CUDA_GRAPH_MODEL=1 \
PPIFLOW_USE_TRITON_IPA=1 \
PPIFLOW_USE_TRITON_ROT_UPDATE=1 \
PPIFLOW_FUSE_ATTENTION_QKV=1 \
PPIFLOW_FUSE_ATTENTION_QKVG=1 \
PPIFLOW_USE_TRITON_TRI_ATTENTION=1 \
PPIFLOW_FUSE_IPA_PROJECTIONS=1 \
PPIFLOW_USE_TRITON_TRI_MUL_GATE=1 \
/hzeng/miniconda3/envs/ppiflow/bin/python tool/PPIFlow/sample_antibody_nanobody.py \
  --antigen_pdb example/target_and_framework_pdb/1IJZ_IL13.pdb \
  --framework_pdb example/target_and_framework_pdb/7eow_nanobody_framework.pdb \
  --antigen_chain C \
  --heavy_chain A \
  --specified_hotspots "C10,C13,C14,C100,C106,C107" \
  --cdr_length "CDRH1,8-8,CDRH2,8-8,CDRH3,15-15" \
  --samples_per_target 20 \
  --config tool/PPIFlow/configs/inference_nanobody.yaml \
  --model_weights /tos/hzeng/models/nanobody.ckpt \
  --output_dir /tmp/ppiflow_fork_sample20_fixed \
  --name IL13 2>&1 | tee /tmp/ppiflow_fork_sample20_fixed.log
```

已测结果：

- 原版：`Sample finished in 140.18 seconds`
- fork 优化版：`Sample finished in 83.90 seconds`
- 加速：约 `1.67x`

## 可变长度 sample20 对比

把 `--cdr_length` 改成 `CDRH3,9-21`，更接近真实使用。

原版：

```bash
cd /hzeng/prj/ppi_flow_series/raw/PPIFlow
rm -rf /tmp/ppiflow_raw_sample20_var
/usr/bin/time -f 'wall_seconds %e' -o /tmp/ppiflow_raw_sample20_var.time \
env CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 \
/hzeng/miniconda3/envs/ppiflow/bin/python tool/PPIFlow/sample_antibody_nanobody.py \
  --antigen_pdb example/target_and_framework_pdb/1IJZ_IL13.pdb \
  --framework_pdb example/target_and_framework_pdb/7eow_nanobody_framework.pdb \
  --antigen_chain C \
  --heavy_chain A \
  --specified_hotspots "C10,C13,C14,C100,C106,C107" \
  --cdr_length "CDRH1,8-8,CDRH2,8-8,CDRH3,9-21" \
  --samples_per_target 20 \
  --config tool/PPIFlow/configs/inference_nanobody.yaml \
  --model_weights /tos/hzeng/models/nanobody.ckpt \
  --output_dir /tmp/ppiflow_raw_sample20_var \
  --name IL13 2>&1 | tee /tmp/ppiflow_raw_sample20_var.log
```

fork 优化版：

```bash
cd /hzeng/prj/ppi_flow_series/hzeng/PPIFlow
rm -rf /tmp/ppiflow_fork_sample20_var
/usr/bin/time -f 'wall_seconds %e' -o /tmp/ppiflow_fork_sample20_var.time \
env CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 \
PPIFLOW_USE_CUDA_GRAPH_MODEL=1 \
PPIFLOW_USE_TRITON_IPA=1 \
PPIFLOW_USE_TRITON_ROT_UPDATE=1 \
PPIFLOW_FUSE_ATTENTION_QKV=1 \
PPIFLOW_FUSE_ATTENTION_QKVG=1 \
PPIFLOW_USE_TRITON_TRI_ATTENTION=1 \
PPIFLOW_FUSE_IPA_PROJECTIONS=1 \
PPIFLOW_USE_TRITON_TRI_MUL_GATE=1 \
/hzeng/miniconda3/envs/ppiflow/bin/python tool/PPIFlow/sample_antibody_nanobody.py \
  --antigen_pdb example/target_and_framework_pdb/1IJZ_IL13.pdb \
  --framework_pdb example/target_and_framework_pdb/7eow_nanobody_framework.pdb \
  --antigen_chain C \
  --heavy_chain A \
  --specified_hotspots "C10,C13,C14,C100,C106,C107" \
  --cdr_length "CDRH1,8-8,CDRH2,8-8,CDRH3,9-21" \
  --samples_per_target 20 \
  --config tool/PPIFlow/configs/inference_nanobody.yaml \
  --model_weights /tos/hzeng/models/nanobody.ckpt \
  --output_dir /tmp/ppiflow_fork_sample20_var \
  --name IL13 2>&1 | tee /tmp/ppiflow_fork_sample20_var.log
```

已测单次结果：

- 原版：`Sample finished in 150.02 seconds`
- fork 优化版：`Sample finished in 103.42 seconds`
- 加速：约 `1.45x`

这组可变长度结果不是严格同长度分布。该次原版平均 CDRH3 长度为 `14.15`，fork 平均 CDRH3 长度为 `15.60`，所以加速比偏保守。

## 结果检查

查看脚本内端到端时间：

```bash
rg "Sample finished" /tmp/ppiflow_*sample20*.log
```

查看外部 wall time：

```bash
cat /tmp/ppiflow_*sample20*.time
```

确认产物数量：

```bash
find /tmp/ppiflow_fork_sample20_fixed -maxdepth 1 -name 'IL13_*.pdb' | wc -l
```

检查是否有失败：

```bash
rg "Traceback|error|Failed to read" /tmp/ppiflow_*sample20*.log
```

统计可变长度分布：

```bash
python - <<'PY'
import re
for name, path in [
    ("raw", "/tmp/ppiflow_raw_sample20_var.log"),
    ("fork", "/tmp/ppiflow_fork_sample20_var.log"),
]:
    vals = [int(x) for x in re.findall(r"'CDRH3': (\d+)", open(path).read())]
    print(name, "count", len(vals), "avg", sum(vals) / len(vals), "min", min(vals), "max", max(vals))
PY
```

## 清理说明

测试输出都在 `/tmp/ppiflow_*`，可以直接删除：

```bash
rm -rf /tmp/ppiflow_raw_* /tmp/ppiflow_fork_*
```

原版仓库可能因为 layer_norm extension 编译而出现构建产物变更。如需恢复原版仓库干净状态：

```bash
cd /hzeng/prj/ppi_flow_series/raw/PPIFlow
git restore -- tool/PPIFlow/models/layer_norm/build.ninja \
  tool/PPIFlow/models/layer_norm/fastfold_layer_norm_cuda.so \
  tool/PPIFlow/models/layer_norm/layer_norm_cuda.o \
  tool/PPIFlow/models/layer_norm/layer_norm_cuda_kernel.cuda.o
rm -f tool/PPIFlow/models/layer_norm/.ninja_deps \
  tool/PPIFlow/models/layer_norm/.ninja_log
```
