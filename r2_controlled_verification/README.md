# Round-2 Controlled Verification / 二审单因子受控验证

This archive accompanies Section 3.3.3, Table 5 and the stride-4/8 comparison under the Table 7 profiling protocol in the revised DGC-Det manuscript. The six alternatives each change one design choice relative to the full model. All runs use the fixed CHV split, 100 epochs and seeds 0, 1 and 2. The validation-selected EMA checkpoint is evaluated on the test split.

本目录对应修回稿第 3.3.3 节、表 5，以及按表 7 口径开展的步长 4/8 部署开销对比。六组对照各自在完整模型上替换一项设计，使用 CHV 固定划分、100 轮训练和种子 0、1、2。各次运行依据验证集选择 EMA 检查点，再在测试集评估。

## Controls / 对照方案

| Directory | Design change / 替代设计 |
| --- | --- |
| `learnable_lowpass` | Replace the fixed binomial kernel with a learnable 3×3 depthwise kernel of the same initial values / 将固定二项式核换为同初值的可学习 3×3 深度卷积核 |
| `post_lowpass` | Apply the fixed low-pass filter after downsampling / 将固定低通滤波移至下采样之后 |
| `stride16_only` | Keep the 8→16 feedback stage / 仅保留 8→16 回流 |
| `softmax_weighted` | Use neighborhood softmax-weighted alignment / 将中心参照残差对齐替换为邻域 softmax 加权对齐 |
| `linear_gate` | Use a zero-initialized linear query gate / 将查询门控替换为零初始化线性门控 |
| `stride4_c4` | Use the stride-4 backbone feature as the fine-detail source / 将细节引出位置换为主干步长 4 特征 |

## Records and scripts / 记录与脚本

| Records / 记录 | Code and scope / 代码与范围 |
| --- | --- |
| [Run records](results/) and [seed-0 summary](results/s0_summary.json), [three-seed summary](results/s12_summary.json) | [Seed 0](scripts/run_r2_controls.py) and [seeds 1–2](scripts/run_r2_controls_s12.py). Each `results/<variant>/seedN/` has the training configuration, manifest, metrics, run summary, epoch-level validation history and two logs. / 各运行包含训练配置、清单、指标、汇总、逐轮验证历史和两份日志。 |
| [Full reference](results/full_reference_diag.json), [fixed and learned low-pass diagnostics](results/learnable_lowpass/), [gate comparison](results/linear_gate/) | Low-pass frequency response and query-gate distributions are evaluated by the training/evaluation scripts. / 低通核频响与门控分布由训练评估脚本诊断。 |
| [No-retraining diagnostics](results/zero_retrain_diagnostics/) | [Candidate and feedback diagnostics](scripts/analyze_top300_candidates.py) profile initial candidate composition and D₁₆/D₃₂ feedback feature quality. [Top-300 box evaluation](scripts/eval_true_top300.py) uses the initial regressed reference boxes for recall. / 前者统计候选构成与回传特征质量，后者用初始回归参考框计算候选召回。 |
| [Stride 4](results/table7_protocol_stride4.json), [stride 8](results/table7_protocol_stride8.json) | [Table 7 protocol](scripts/bench_stride4_table7_protocol.py) and [GPU and end-to-end benchmark](scripts/bench_gpu_and_e2e.py). / 表 7 部署态统一口径及 GPU、端到端测速。 |

The `stride16_only/seed0` records come from the archived single-stage run `chv_decoder_stride16_antialias_feedback_seed0_100e_20261115`. Its epoch log is stored as `validation_history.jsonl`. Seed-0 precision and recall for this run appear in the three-seed summary and its aggregation code. The public logs retain the recorded lines with local path prefixes replaced. Configuration and checkpoint hashes refer to their original archived inputs.

`stride16_only/seed0` 沿用归档实验 `chv_decoder_stride16_antialias_feedback_seed0_100e_20261115`，逐轮记录统一命名为 `validation_history.jsonl`。该次运行的 P、R 见三种子汇总和汇总脚本。公开日志保留原始记录行，并对本地路径前缀作了替换。清单中的配置和检查点哈希对应归档时的原始输入。

## Verification and reruns / 核查与重跑

For numerical verification, use `test` in each `metrics.json` and `three_seed_summary` in `s12_summary.json`. Run-level AP/P/R use fractions. The three-seed summary reports percentages and sample standard deviations. Review the `diagnostics` fields in the relevant configurations’ metrics files for frequency response, gate distributions and pre-/post-downsampling feedback quality.

复核表 5 时可对照各次运行 `metrics.json` 的 `test` 字段和 `s12_summary.json` 的 `three_seed_summary`。单次 AP/P/R 为小数，三种子汇总为百分数和样本标准差。低通核频响、门控分布以及前置和后置低通的回传特征质量，见对应组指标文件的 `diagnostics` 字段。

The six scripts are the archived experiment entry points with configurable paths. To rerun, obtain CHV and its fixed split from the [data guide](../data/README.md). Set `DGC_R2_ARCHIVE` to a prepared experiment archive containing the matching DEIMv2 checkout under `code/DEIMv2`, the frozen support modules and configurations used by the scripts (including `dynamic_kernel_runtime` and `fixed_first_table_metrics`), and the source initialization or EMA checkpoints for the run of interest. Use the original directory layout in each script. Optionally set `DGC_R2_SCRATCH` to a scratch disk with space for temporary checkpoints. The commands below use Linux shell syntax and should be run from the repository root. Use one experimental directory per rerun to protect archived records.

若需重跑，先按[数据说明](../data/README.md)准备 CHV 及固定划分，再将 `DGC_R2_ARCHIVE` 指向准备好的实验归档根目录。目录应含 `code/DEIMv2` 对应版本、脚本所需冻结依赖及配置，以及指定运行所需的初始化或 EMA 检查点。归档布局以脚本中的路径为准，可通过 `DGC_R2_SCRATCH` 指定具有充足空间的临时盘。下列命令使用 Linux Shell 语法，请在仓库根目录执行，并为重跑使用独立目录。

```sh
export DGC_R2_ARCHIVE="$PWD/runs/r2_archive"
export DGC_R2_SCRATCH="$PWD/runs/r2_scratch"
python r2_controlled_verification/scripts/run_r2_controls.py queue learnable_lowpass
python r2_controlled_verification/scripts/run_r2_controls_s12.py queue learnable_lowpass_s1 learnable_lowpass_s2
python r2_controlled_verification/scripts/analyze_top300_candidates.py
python r2_controlled_verification/scripts/eval_true_top300.py
python r2_controlled_verification/scripts/bench_stride4_table7_protocol.py
python r2_controlled_verification/scripts/bench_gpu_and_e2e.py
```

The archive omits datasets and training checkpoints. The deployment checkpoint in Releases is for inference. Exact score and timing reruns require the matching training states and runtime, and timing also depends on the GPU and measurement protocol.

公开归档仅含配置、脚本、日志和汇总，部署权重通过 Releases 提供。逐项重跑需匹配的训练状态和运行环境，延迟另受 GPU 与测量口径影响。
