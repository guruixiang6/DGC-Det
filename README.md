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

The Table 6 protocol uses RTX 4080 SUPER, FP32, 640×640, batch 1, three CPU threads and TF32 disabled. Use the fixed set of 24 CHV validation images for eight warmups and three measured passes (72 samples). Timing covers host RGB resizing through returning predictions to the host. Forward GFLOPs count convolution, linear/matrix arithmetic and bilinear grid sampling. The profiler runs the models supplied in this repository. The other Table 6 rows are manuscript results.

表 6 使用 RTX 4080 SUPER、FP32、640×640、批量 1、3 个 CPU 线程并关闭 TF32。按固定顺序读取 24 张 CHV 验证图像，预热 8 次，计时 3 遍共 72 次，覆盖从主机 RGB 图像缩放到预测返回主机的过程。GFLOPs 统计前向卷积、线性与矩阵运算及双线性采样。脚本可测量仓库提供的模型，其余表 6 数据为定稿结果。

```bash
python scripts/profile_deploy.py --deimv2 vendor/DEIMv2 --config configs/dgc_det_chv.yml \
  --checkpoint runs/chv_s0/best_stg1.pth --images data/chv/valid/images
```

## Results / 实验结果

Tables 1, 2 and 5 report mean ± sample standard deviation across seeds 0, 1 and 2, in percent. Table 6 reports the CHV seed-0 deployment measurements. 表 1、2、5 以百分数报告三种子均值 ± 样本标准差，表 6 为 CHV 种子 0 部署结果。

<details>
<summary>Table 1 / 表 1 · General detectors / 通用检测器</summary>

CSV: [main_comparison_3seed.csv](results/main_comparison_3seed.csv)

| Dataset / 数据集 | Model / 模型 | mAP50–95 | AP50 | AP75 | APs | APm | APl | P | R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHV | DEIMv2-N | 52.57±0.34 | 89.09±0.60 | 55.95±0.21 | 28.94±1.56 | 53.74±0.58 | 66.60±0.28 | 87.82±1.06 | 85.25±0.45 |
| CHV | D-FINE-N | 51.70±0.21 | 88.46±0.21 | 53.16±0.48 | 27.29±0.21 | 51.97±0.44 | 66.34±0.35 | 90.10±1.56 | 82.04±0.92 |
| CHV | RT-DETR-R18 | 52.71±0.15 | 90.12±0.50 | 54.98±0.63 | 33.02±0.55 | 52.27±0.35 | 66.01±0.34 | 88.16±1.43 | 85.10±1.30 |
| CHV | RT-DETRv2-R18 | 51.82±0.50 | 88.87±1.28 | 53.68±0.10 | 29.48±0.49 | 51.36±0.75 | 65.67±0.84 | 85.79±3.54 | 84.08±0.39 |
| CHV | YOLOv8n | 50.00±0.66 | 87.50±1.21 | 51.30±1.68 | 24.91±1.47 | 51.07±0.76 | 64.71±0.67 | 89.29±2.97 | 81.97±2.12 |
| CHV | YOLO11n | 49.64±0.19 | 87.46±1.35 | 49.22±1.19 | 24.66±1.16 | 50.91±0.61 | 64.07±0.60 | 88.99±1.00 | 82.11±1.74 |
| CHV | YOLO26n | 50.95±0.31 | 89.06±0.41 | 52.94±1.30 | 25.08±0.71 | 51.31±1.33 | 64.80±0.33 | 91.32±1.90 | 83.69±0.65 |
| CHV | DGC-Det | 53.57±0.20 | 90.76±0.39 | 56.31±1.06 | 29.69±1.47 | 53.92±0.14 | 67.70±0.32 | 89.13±0.53 | 86.76±0.49 |
| CHVG | DEIMv2-N | 58.33±0.43 | 91.52±0.66 | 61.65±0.62 | 30.50±1.39 | 55.20±0.23 | 75.11±1.20 | 85.24±1.31 | 89.19±1.38 |
| CHVG | D-FINE-N | 57.52±0.43 | 89.89±0.83 | 62.48±0.68 | 28.69±1.22 | 54.50±0.50 | 75.05±1.02 | 83.52±3.23 | 87.73±1.61 |
| CHVG | RT-DETR-R18 | 58.79±0.23 | 90.38±0.55 | 64.45±1.01 | 35.03±0.39 | 56.76±0.22 | 73.72±0.70 | 83.57±1.41 | 87.30±0.16 |
| CHVG | RT-DETRv2-R18 | 58.56±0.57 | 90.46±0.68 | 65.16±0.48 | 35.94±2.13 | 56.20±0.74 | 72.51±0.12 | 85.79±0.60 | 86.47±1.94 |
| CHVG | YOLOv8n | 56.83±0.15 | 90.17±0.32 | 63.18±1.40 | 32.66±1.70 | 53.12±0.21 | 71.77±1.18 | 85.51±1.38 | 86.39±0.94 |
| CHVG | YOLO11n | 56.86±0.12 | 90.28±0.18 | 62.69±1.15 | 34.56±1.72 | 53.67±0.72 | 72.56±1.35 | 88.44±1.66 | 85.51±1.02 |
| CHVG | YOLO26n | 57.20±0.29 | 91.03±0.44 | 63.92±0.95 | 29.80±0.99 | 54.11±0.52 | 73.49±0.60 | 88.97±0.43 | 87.24±0.49 |
| CHVG | DGC-Det | 59.24±0.14 | 91.87±0.53 | 64.04±1.03 | 33.40±0.86 | 55.67±0.11 | 74.94±0.90 | 85.55±0.61 | 90.05±0.89 |
| Pictor-PPE | DEIMv2-N | 52.89±0.19 | 82.05±0.20 | 54.29±1.52 | 24.90±0.49 | 55.79±0.56 | 79.13±1.12 | 87.20±4.71 | 74.84±2.05 |
| Pictor-PPE | D-FINE-N | 50.28±0.11 | 79.46±0.16 | 51.64±0.29 | 22.50±0.24 | 52.83±1.11 | 77.62±0.69 | 86.52±0.82 | 73.51±0.28 |
| Pictor-PPE | RT-DETR-R18 | 59.49±0.26 | 85.20±0.22 | 63.72±0.94 | 28.78±0.49 | 63.38±0.78 | 84.22±0.29 | 86.83±0.82 | 79.18±0.31 |
| Pictor-PPE | RT-DETRv2-R18 | 54.09±2.91 | 79.16±3.99 | 58.72±2.96 | 25.32±2.73 | 56.74±3.02 | 73.88±6.43 | 81.01±2.78 | 74.40±4.77 |
| Pictor-PPE | YOLOv8n | 46.73±0.24 | 74.38±0.49 | 47.97±0.86 | 21.31±0.48 | 51.93±0.92 | 71.23±0.13 | 85.21±2.59 | 68.74±0.82 |
| Pictor-PPE | YOLO11n | 47.34±0.45 | 76.17±0.18 | 47.92±0.69 | 22.72±1.08 | 51.60±1.19 | 71.94±0.09 | 84.55±1.17 | 70.83±1.01 |
| Pictor-PPE | YOLO26n | 50.42±1.16 | 78.12±1.04 | 51.97±1.61 | 21.85±0.98 | 53.35±1.39 | 77.81±1.51 | 87.34±2.97 | 72.36±0.58 |
| Pictor-PPE | DGC-Det | 54.83±0.76 | 83.93±0.43 | 57.85±0.63 | 27.31±0.52 | 56.88±0.67 | 78.93±0.46 | 87.11±2.15 | 75.99±0.15 |

</details>

<details>
<summary>Table 2 / 表 2 · PPE-specific detectors / PPE 专用检测器</summary>

CSV: [main_comparison_3seed.csv](results/main_comparison_3seed.csv)

| Dataset / 数据集 | Model / 模型 | mAP50–95 | AP50 | AP75 | APs | APm | APl | P | R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHV | iGAM-YOLOv8s (2026) | 50.58±0.34 | 87.77±0.26 | 53.52±0.72 | 23.51±0.72 | 51.27±0.40 | 64.23±0.22 | 90.16±0.60 | 84.06±0.17 |
| CHV | Mamba-YOLO-L (2025) | 48.05±0.13 | 86.42±0.33 | 48.42±1.44 | 23.86±0.34 | 48.63±0.87 | 62.62±0.36 | 89.74±1.06 | 81.98±0.80 |
| CHV | MFG-DETR (2026) | 47.07±0.69 | 85.19±1.09 | 47.26±1.51 | 26.14±0.61 | 47.21±0.97 | 59.42±1.49 | 89.00±1.97 | 79.80±3.13 |
| CHV | DGC-Det | 53.57±0.20 | 90.76±0.39 | 56.31±1.06 | 29.69±1.47 | 53.92±0.14 | 67.70±0.32 | 89.13±0.53 | 86.76±0.49 |

</details>

<details>
<summary>Table 5 / 表 5 · Helmet transfer without fine-tuning / 安全帽无微调迁移</summary>

CSV: [cross_dataset_3seed.csv](results/cross_dataset_3seed.csv)

| Dataset / 数据集 | Model / 模型 | Helmet AP | AP50 | AP75 | APs | APm | APl | P | R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Construction-PPE | DEIMv2-N | 57.02±0.05 | 84.14±0.36 | 62.28±0.52 | 18.36±1.57 | 50.80±0.81 | 82.12±0.90 | 93.04±0.57 | 76.43±0.70 |
| Construction-PPE | DGC-Det | 58.94±0.20 | 86.04±0.88 | 65.39±0.76 | 22.68±1.49 | 56.68±1.60 | 80.89±1.04 | 92.74±2.02 | 78.46±1.19 |
| SHEL5K | DEIMv2-N | 41.13±0.73 | 75.04±0.42 | 40.58±0.92 | 34.55±0.64 | 55.59±0.74 | 74.31±2.96 | 89.82±0.54 | 67.65±0.58 |
| SHEL5K | DGC-Det | 41.67±0.37 | 76.75±0.26 | 41.45±1.05 | 35.77±0.50 | 54.60±1.46 | 74.21±1.29 | 89.77±1.14 | 69.79±0.62 |

</details>

<details>
<summary>Table 6 / 表 6 · Deployment efficiency / 部署效率</summary>

CSV: [deployment_efficiency.csv](results/deployment_efficiency.csv)

| Model / 模型 | Params (M) | FP32 (MB) | GFLOPs | Mean (ms) | Median (ms) | P95 (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DEIMv2-N | 3.54 | 13.74 | 6.98 | 21.28 | 18.49 | 30.34 | 47.0 |
| D-FINE-N | 3.73 | 14.44 | 7.28 | 21.63 | 18.52 | 31.17 | 46.2 |
| RT-DETR-R18 | 21.86 | 83.66 | 60.19 | 22.74 | 19.08 | 40.98 | 44.0 |
| RT-DETRv2-R18 | 19.82 | 75.89 | 59.98 | 21.01 | 17.18 | 41.40 | 47.6 |
| YOLOv8n | 3.01 | 11.51 | 8.09 | 44.88 | 24.55 | 143.24 | 22.3 |
| YOLO11n | 2.58 | 9.90 | 6.38 | 23.77 | 16.70 | 58.53 | 42.1 |
| YOLO26n | 2.38 | 9.12 | 5.32 | 26.11 | 16.48 | 72.99 | 38.3 |
| iGAM-YOLOv8s | 13.28 | 50.73 | 36.31 | 16.11 | 13.89 | 23.63 | 62.1 |
| Mamba-YOLO-L | 36.26 | 138.39 | 144.46 | 43.84 | 42.33 | 49.44 | 22.8 |
| MFG-DETR | 20.31 | 77.88 | 70.66 | 49.25 | 45.68 | 74.90 | 20.3 |
| DGC-Det | 3.79 | 14.71 | 9.09 | 25.65 | 22.58 | 39.19 | 39.0 |

</details>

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
