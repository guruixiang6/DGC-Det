# DGC-Det

**面向小尺度个体防护装备的细节引导跨尺度检测模型**

**A Detail-Guided Cross-Scale Model for Small-Object Personal Protective Equipment Detection**

DGC-Det builds on DEIMv2-N for construction-site PPE detection. It selects Top-300 initial queries from the original stride-16 and stride-32 maps. HDPM preserves the stride-8 detail branch for decoder refinement. DGCF aligns coarse semantics to the fine map, feeds detail back through two serial low-pass stages, and gates fine attention per query. During training, MPDIoU replaces GIoU for bounding-box supervision.

DGC-Det 以 DEIMv2-N 为基线，用于施工现场小尺度个体防护装备检测。模型从回流前的步长 16、32 特征筛选 Top-300 初始查询，HDPM 保留步长 8 的高分辨率细节供解码器细化。DGCF 以中心参照局部相关性对齐粗到细语义，经串联两级低通回流增强粗层特征，并通过逐查询门控调节细层贡献。训练阶段采用 MPDIoU 替换 GIoU，加强边界框回归监督。

## Architecture / 架构

**Figure 1 / 图 1 · DGC-Det overview / 总体检测框架**

![DGC-Det architecture](assets/fig1_DGC_Det_overview.png)

**Figure 2 / 图 2 · HDPM and DGCF / 高分辨率细节保留与细节引导跨尺度融合**

![HDPM and DGCF](assets/fig2_HDPM_DGCF_detailed.png)

## Paper-to-code map / 论文与代码映射

| Paper / 论文 | Operation / 操作 | Implementation / 实现 |
| --- | --- | --- |
| (1) | Multi-stride feature projection / 多尺度特征投影 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `encode` |
| (2) | AIFI and coarse fusion / AIFI 与粗尺度融合 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `encode` |
| (3) | Top-300 from pre-feedback stride-16 and stride-32 / 回流前粗尺度 Top-300 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `decoder_input` and upstream ranking |
| (4) | Average pooling and 16-channel normalized descriptors / 平均池化与 16 通道归一化描述符 | [pooled_correlation_fusion.py](dgc_det/pooled_correlation_fusion.py), `PooledLocalCorrelation.forward` |
| (5) | Masked local cosine correlation / 带边界掩码的局部余弦相关性 | [local_correlation_fusion.py](dgc_det/local_correlation_fusion.py), `neighborhood` and `match_probabilities` |
| (6) | Positive neighbor-to-center differences / 邻域相对中心的正差分 | [local_correlation_fusion.py](dgc_det/local_correlation_fusion.py), `center_competition_weights` |
| (7) | Channel-gated alignment residual and stride-8 fusion / 通道门控对齐残差与步长 8 融合 | [pooled_correlation_fusion.py](dgc_det/pooled_correlation_fusion.py), `PooledLocalCorrelation.forward` and encoder `encode` |
| (8) | Fixed 3×3 low-pass kernel / 固定 3×3 低通核 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `init_encoder` and `downsample_feedback` |
| (9) | Serial stride 8 → 16 → 32 feedback / 串联两级回流 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `encode` |
| (10) | Zero-initialized coarse residual gains / 零初始化粗尺度残差增益 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `init_encoder` and `encode` |
| (11) | Per-query gated fine deformable attention / 逐查询门控细尺度可变形注意力 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), `FineResidualAttention.forward` |
| (12) | Image-diagonal-normalized MPDIoU / 图像对角线归一化 MPDIoU | [mpdiou_criterion.py](dgc_det/mpdiou_criterion.py), `image_normalized_mpdiou_loss` |
| (13) | Weighted training loss with MPDIoU / 含 MPDIoU 的加权训练损失 | [mpdiou_criterion.py](dgc_det/mpdiou_criterion.py), `loss_boxes` and upstream loss aggregation |
| Algorithm 1 / 算法 1 | Backbone → coarse queries and three-scale decoder memory → prediction → training loss / 骨干提取、粗层查询与三尺度解码、预测和训练监督 | [coarse_queries_fine_decoder.py](dgc_det/coarse_queries_fine_decoder.py), [mpdiou_criterion.py](dgc_det/mpdiou_criterion.py), [train_dgc_det.py](scripts/train_dgc_det.py) |

## Deployment weights / 部署权重

The [FP32 deployment checkpoint](https://github.com/guruixiang6/DGC-Det/releases/tag/v1.0.0) contains the validation-selected CHV seed-0 EMA model exported as a `state_dict`. Download the checkpoint and its SHA-256 file from the release. Use `configs/dgc_det_chv.yml` with `--checkpoint weights/dgc_det_chv_seed0_deploy_fp32.pth --deployed-state` in the evaluation or profiling command below.

[FP32 部署权重](https://github.com/guruixiang6/DGC-Det/releases/tag/v1.0.0)来自 CHV 种子 0 的验证集最优 EMA 检查点，导出格式为 `state_dict`。从 Release 下载权重及 SHA-256 校验文件后，使用 `configs/dgc_det_chv.yml`，并在下方评估或测速命令中指定 `--checkpoint weights/dgc_det_chv_seed0_deploy_fp32.pth --deployed-state`。

```bash
cd weights
sha256sum -c dgc_det_chv_seed0_deploy_fp32.sha256
cd ..
```

Redistribution and use of these DEIMv2-derived weights follow the [upstream noncommercial license](DEIMv2-LICENSE.md). 该权重遵循 [DEIMv2 上游非商业许可](DEIMv2-LICENSE.md)。

## Reproduction / 复现

Use Linux, Python 3.12, PyTorch 2.3.0, and CUDA 12.1. Run the commands from the repository root. Download and prepare the public datasets as described in [data/README.md](data/README.md). The twelve text lists cover the fixed split manifests and benchmark frame order.

使用 Linux、Python 3.12、PyTorch 2.3.0 和 CUDA 12.1。在仓库根目录执行命令。公开数据下载地址、类别映射、COCO 格式和固定划分见 [数据说明](data/README.md)。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/Intellindust-AI-Lab/DEIMv2.git vendor/DEIMv2
git -C vendor/DEIMv2 checkout 1d2ca42171570c713e78fc6a766ec5104b7f4724
mkdir -p weights
curl -fL https://huggingface.co/Intellindust/DEIMv2_HGNetv2_N_COCO/resolve/main/model.safetensors \
  -o weights/deimv2_n_coco.safetensors
```

The training entry point verifies the official COCO file by SHA-256. The paired models use the same pretrained shared tensors and task class heads, and the same 100-epoch, 640×640, batch-32 FP32 training recipe. New tensors follow the frozen model initialization. The upstream solver selects the EMA checkpoint using validation AP. Reported tests use separately held-out images.

训练入口校验官方 COCO 权重的 SHA-256。配对模型共享适用的预训练张量与任务分类头，均以 640×640、批量 32、FP32 训练 100 轮。新增张量按定稿实验初始化。上游训练器按验证集 AP 选择 EMA 检查点，测试结果来自独立测试划分。

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
for dataset in chv chvg pictor; do
  for seed in 0 1 2; do
    python scripts/train_dgc_det.py --deimv2 vendor/DEIMv2 \
      --config "configs/dgc_det_${dataset}.yml" --seed "$seed" \
      --coco-weights weights/deimv2_n_coco.safetensors --output "runs/${dataset}_s${seed}"
  done
done
for seed in 0 1 2; do
  python scripts/train_dgc_det.py --deimv2 vendor/DEIMv2 \
    --config configs/deimv2_n_baseline_chv.yml --seed "$seed" \
    --coco-weights weights/deimv2_n_coco.safetensors --output "runs/baseline_chv_s${seed}"
done
```

**Within-dataset and cross-dataset evaluation / 主实验与跨数据集评估**

The evaluator uses original-image COCO areas. Macro P/R uses category-aware one-to-one matching at IoU 0.50 and the peak of the mean F1 curve smoothed over a 1,000-point confidence grid. CLI metrics are fractions, while paper tables are percentages. For cross-dataset tests, the four CHV helmet colors are merged after the native Top-300 output, with no additional NMS. Apply the same evaluation to each seed and report the mean and sample standard deviation.

评估脚本以原图标注面积计算 COCO 指标。宏平均 P/R 使用 IoU 0.50 的同类一对一匹配，在包含 1,000 个置信度点的平滑平均 F1 曲线上取峰值。脚本输出比例，论文表格使用百分数。跨数据集评估保留原生 Top-300 输出并合并 CHV 四种安全帽颜色，无额外 NMS。逐种子评估后汇报均值和样本标准差。

```bash
python scripts/eval_coco_pr.py --deimv2 vendor/DEIMv2 --config configs/dgc_det_chv.yml \
  --checkpoint runs/chv_s0/best_stg1.pth --images data/chv/test/images \
  --annotations data/chv/annotations/instances_test.json

python scripts/eval_coco_pr.py --deimv2 vendor/DEIMv2 --config configs/dgc_det_chv.yml \
  --checkpoint runs/chv_s0/best_stg1.pth --images data/construction/valid/images \
  --annotations data/construction/annotations/instances_valid.json --chv-helmets

python scripts/eval_coco_pr.py --deimv2 vendor/DEIMv2 --config configs/dgc_det_chv.yml \
  --checkpoint runs/chv_s0/best_stg1.pth --images data/shel5k/test/images \
  --annotations data/shel5k/annotations/instances_test.json --chv-helmets
```

For the CHV baseline, substitute its own config and validation-selected checkpoint. For CHVG and Pictor-PPE, change the model config, checkpoint and test data together. For the external tests, match the paper's FP32 devices with CUDA for seed 0 and `--device cpu` for seeds 1 and 2. The evaluator also accepts COCO-format prediction JSON with `--predictions`.

评估 CHV 基线时使用基线配置和其验证集最优检查点。评估 CHVG、Pictor-PPE 时同时替换配置、检查点和测试集路径。外部测试按论文协议对种子 0 使用 CUDA，种子 1、2 使用 `--device cpu`，均使用 FP32。也可通过 `--predictions` 直接评估 COCO 格式预测文件。

**Deployment profiling / 部署效率测量**

The Table 6 protocol uses RTX 4080 SUPER, FP32, 640×640, batch 1, three CPU threads and TF32 disabled. Use the fixed set of 24 CHV validation images for eight warmups and three measured passes (72 samples). Timing covers host RGB resizing through returning predictions to the host. Forward GFLOPs count convolution, linear/matrix arithmetic and bilinear grid sampling. The profiler runs the models supplied in this repository.

表 6 使用 RTX 4080 SUPER、FP32、640×640、批量 1、3 个 CPU 线程并关闭 TF32。按固定顺序读取 24 张 CHV 验证图像，预热 8 次，计时 3 遍共 72 次，覆盖从主机 RGB 图像缩放到预测返回主机的过程。GFLOPs 统计前向卷积、线性与矩阵运算及双线性采样。脚本可测量仓库提供的模型。

```bash
python scripts/profile_deploy.py --deimv2 vendor/DEIMv2 --config configs/dgc_det_chv.yml \
  --checkpoint runs/chv_s0/best_stg1.pth --images data/chv/valid/images
```

## Acknowledgments and license / 致谢与许可

We thank the authors of [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2), the [MPDIoU](https://arxiv.org/abs/2307.07662v1) authors, and the dataset providers. The [MIT license](LICENSE) covers the original DGC-Det code and documentation contributed here. DEIMv2, its pretrained models and the DEIMv2-derived integration and configuration portions retain the upstream [noncommercial license](DEIMv2-LICENSE.md). Consult the respective publishers for dataset terms.

感谢 DEIMv2、MPDIoU 及各数据集的作者。DGC-Det 自有代码与说明文档采用 [MIT 许可](LICENSE)。DEIMv2、上游预训练权重及源自 DEIMv2 的集成代码和配置部分遵循 [上游非商业许可](DEIMv2-LICENSE.md)。数据集使用条款以各发布方为准。

## Citation / 引用

顾瑞祥，方贤进。面向小尺度个体防护装备的细节引导跨尺度检测模型。2026。

```bibtex
@misc{gu2026dgcdet,
  author = {Gu, Ruixiang and Fang, Xianjin},
  title = {A Detail-Guided Cross-Scale Model for Small-Object Personal Protective Equipment Detection},
  year = {2026}
}
```

## Round-2 Controlled Verification / 二审单因子受控验证

See the [round-2 verification archive](r2_controlled_verification/) for six CHV controls across three seeds, their configurations and logs, and the frequency response, query gating, Top-300 candidates, feedback feature quality and deployment diagnostics.

[二审受控验证归档](r2_controlled_verification/)提供六组 CHV 三种子对照的配置与日志，并附低通核频响、查询门控、Top-300 候选、回传特征质量和部署开销的核查材料。
