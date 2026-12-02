# Dataset access / 数据获取

Download the datasets from their original providers and follow their respective terms. The MIT license in this repository applies to the project code as described in the root README. Image and annotation files stay in your local data directory.

请从数据发布方下载图片和标注并遵循相应使用条款。仓库内的 `splits/` 只列出实验实际使用的文件名。外部数据集仅用于 CHV 权重的零微调测试。

| Dataset | Author or publisher / 发布方 | Frozen image counts / 固定图像数 |
| --- | --- | --- |
| CHV | [Author repository](https://github.com/ZijianWang-ZW/PPE_detection) · [Dataset paper](https://doi.org/10.3390/s21103478) | train 1,064 · valid 133 · test 133 |
| CHVG | [Author dataset on Figshare, V1](https://doi.org/10.6084/m9.figshare.19625166.v1) · [Dataset paper](https://doi.org/10.7717/peerj-cs.999) | train 1,359 · valid 169 · test 171 |
| Pictor-PPE | [CIBER Lab repository](https://github.com/ciber-lab/pictor-ppe) · [Dataset paper](https://doi.org/10.1016/j.autcon.2020.103085) | Approach 1, crowdsourced: train 502 · valid 120 · test 152 |
| Construction-PPE | [Ultralytics November 2026 release](https://github.com/ultralytics/ultralytics/pull/27005) | valid 200 · 294 helmet instances |
| SHEL5K | [Mendeley Data V4](https://data.mendeley.com/datasets/9rcv8mm682/4) | held-out test 500 · 1,793 helmet instances |

## Local COCO layout / 本地 COCO 格式

Run from the repository root. Each training dataset directory contains `train/images/`, `valid/images/`, `test/images/` and `annotations/instances_{train,valid,test}.json`. Create each manifest from the matching `splits/{dataset}_{split}.txt` in its published order, assigning increasing image IDs so that DEIMv2 reads the same sample order. Resolve `images[].file_name` relative to that split's image directory. Use dimensions from each released image and pixel-space `[x,y,width,height]` boxes, with `area` and `iscrowd` set according to COCO. Retain every listed image, including images without annotations. Resolve source class names before assigning the target IDs below.

训练入口按 COCO 图像 ID 升序核查文件名顺序。转换时按清单顺序分配图像 ID，发布方的类别按下表重编号。划分内保留空标注图片，Pictor-PPE 保留人体和安全帽。

| Dataset | Category ID → name |
| --- | --- |
| CHV | 0 person, 1 vest, 2 blue_helmet, 3 red_helmet, 4 white_helmet, 5 yellow_helmet |
| CHVG | 0 person, 1 vest, 2 glass, 3 head, 4 red, 5 yellow, 6 blue, 7 white |
| Pictor-PPE | 0 person, 1 helmet |
| Construction-PPE | Evaluate original helmet boxes, assigning the target category the name `helmet`. |
| SHEL5K | Convert original V4 VOC helmet annotations to COCO from the listed 500 images, preserving annotation geometry. |

| Dataset | Source conversion and expected annotation counts / 转换规则与标注数 |
| --- | --- |
| CHV | Use the `images/` and `annotations/` folders from the author's CHV archive. Convert normalized center-coordinate boxes to original-image pixel coordinates. / 使用作者归档中的原图及标注，将归一化中心坐标转为原图像素坐标。 Train 7,208 · valid 917 · test 1,084. |
| CHVG | Match JPEG and Pascal VOC XML by basename in `CHVG-Dataset.zip` (MD5 `0239c0b26cf7f25dff4237e7a535a9a2`). Use the released 640×640 JPEGs and convert XML coordinates directly from corners to width and height after clipping to the image. / 归档中的 640×640 图像与 XML 同名配对，角点坐标裁至图像边界后转成宽高。 Train 9,161 · valid 1,169 · test 1,274. |
| Pictor-PPE | In the crowdsourced Approach 1 TSV, the first field is the filename. Subsequent fields contain `x1,y1,x2,y2,label`. Keep source label `2` as person and `0` as helmet. Clip corners to image bounds and preserve the listed order. / 读取众包 Approach 1 的 TSV。源类别 2 对应人体，0 对应安全帽。 Train 2,731 · valid 693 · test 719. |

Put the external manifests at `data/construction/annotations/instances_valid.json` and `data/shel5k/annotations/instances_test.json`, with images in `data/construction/valid/images/` and `data/shel5k/test/images/`. The evaluator derives the target category ID from the name `helmet` and maps the CHV colors after Top-300. `chv_valid_profile.txt` records the exact ordered 24-image selection from the CHV validation split used for timing.
