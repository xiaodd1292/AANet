# A²RNet 船舶重识别复现代码

本文最终配置在 D08（SAM O5、SAP P03、TAR T06）上加入跨摄像头同船特征扰动。论文结果表将该配置记为 `crosssham`，原实验队列记为 `crosscam`。`train.py train` 和 `train.py smoke` 默认启用它。随机种子为 2026，检索只使用图像。

## 在已有服务器上复现

将代码包解压到新目录，进入其 `AAnet_D08` 子目录。以下示例在已有 `cuda13` 环境和 `/home/ydx/data1` 图像的服务器上运行。VesslReID 与 warship 的训练文本特征已随包提供。VesslReID 可以实际检验跨摄像头配对。

```bash
conda activate cuda13
cd /home/ydx/compare
unzip AANet_crosssham.zip -d AANet_crosssham_release
cd AANet_crosssham_release/AAnet_D08
python -u train.py train --dataset VesslReID
```

训练命令先执行 20 步冒烟检查，随后从原始 ImageNet 权重开始 100 轮完整训练。项目在 `runs_crosssham/<数据集>/smoke/` 和 `runs_crosssham/<数据集>/full/` 分别保存两个阶段的结果。训练中断后再次执行同一条命令即可从已保存的轮次继续。只想检查启动、反向传播和导出时，可执行 `python train.py smoke --dataset VesslReID`。

五个数据集各自初始化、训练、评估，单 GPU 按顺序运行。原服务器完成的五集实验已经生成过全部五份训练文本材料，可直接复用该目录。

```bash
python -u train.py train --dataset all --materials-dir /home/ydx/compare/aanet_d08_sameid_sham_five_seed2026_results/materials
```

也可以从原始标注与补标缓存准备包内缺少的三份训练文本，再运行全部数据集。

```bash
python -m data.prepare --dataset all
python -u train.py train --dataset all
```

### 数据和材料

- 图像根目录默认为 `/home/ydx/data1`。每个数据集沿用 `bounding_box_train`、`query` 和 `bounding_box_test`。使用 `--data-root` 可以指定同一份重建数据的其他存放位置。
- warship 和 VesslReID 的训练文本完整。工程随附的 `materials/warship.pt` 含 4,482 行，`materials/VesslReID.pt` 含 18,794 行。后者的训练张量摘要已与服务器原报告逐字节校验；每次运行还会验证实际图像文件。重新制作时，准备程序读取对应的 `<数据集>_sap_v2_r1/mdpr_all_cache.pt` 及标注，提取训练行。
- CMshipReID、ship_datasets、ShipReID-2400 使用原实验补标后的有效训练文本。首次准备时需要原服务器上的标注、材料目录 `/home/ydx/compare/diagnostics/candidate5_masked_material` 和补标记录 `/home/ydx/compare/diagnostics/candidate5_sap_retry`，以及用于核对编码器来源的 `/home/ydx/data1/warship_sap_v2_r1/sap_fields_train_v1.pt`。位置改变时，给准备命令传入 `--legacy-material-root` 和 `--retry-root`。缺文本的图像依然参与原生损失和 TAR。
- 准备完成后，移动项目时一并复制 `materials/<数据集>.pt`。日常训练读取这份训练文本特征和重建图像。单独评估只需要图像和该数据集训练好的推理权重。

### 查看结果与复评

```bash
cat runs_crosssham/VesslReID/full/result.json
python train.py evaluate --dataset VesslReID
```

要复评另存的最终推理权重，可在评估命令后加 `--checkpoint /path/to/model_final.pth`，数据集名称应与该权重的训练数据一致。

## 固定配方

| 部分 | D08 的实现 |
|---|---|
| 输入与采样 | 384 × 128；每批 6 个训练身份，每身份 4 张。增强、采样与原实验使用相同的按轮次派生的随机序列。 |
| 原生网络 | 冻结 stem 参数，保留双分支、原生池化和批次擦除。目标身份分类与三元组损失参与每批更新。 |
| SAM O5 | 第一分支输入处，使用 3、5、9 三种邻域的中心与周围特征差构造有界残差。初始有效门值 0.005；SAM 参数的权重衰减为 0。训练和推理均启用。 |
| SAP P03 | 从第一个 BN 图像向量分别预测同训练身份其他图像的文本共识，以及本图文本与共识正交的残差。共识占 0.75，总系数在前 8 轮升至 0.12。 |
| TAR T06 | 在当前批次中按训练图像去重。对每个有效锚点，从支持图像计算类别中心，排除锚点自身，再按与中心的一致性加权。第 6 轮启用，5 轮内系数升至 0.05。 |
| D08 时序 | 第 1–59 轮按绝对批次位置交替使用 SAP ×2、TAR ×2；第 60–100 轮每个批次同时使用 SAP ×1、TAR ×1。模块自身的预热系数继续生效。 |
| crosssham 训练项 | 第 6–59 轮，在当前批次内为锚点抽取同身份、不同已知摄像头、不同图片的一个伙伴。五个原生分类头共用该伙伴；朝其特征方向移动，位移上限为锚点特征范数的 8%。每头将有效行的身份交叉熵之和除以原批次大小，再对五头取平均。第 6–10 轮线性升至系数 0.04。没有有效伙伴的样本只参与 D08 原目标。|
| 固定终点 | 第 100 轮结束，平均第 60–100 轮共 41 份参数；用第 100 轮的训练输入重算 BN 统计量。 |
| 评估 | 单图前向拼接五个 256 维 BN 向量，得到 1280 维描述子。使用 FP32、L2 归一化、平方欧氏距离。指标计算时只排除同身份且同摄像头的 gallery 图像。 |

`smoke.json` 中的 `crosssham_probe` 记录真实跨摄像头配对的梯度检查结果。完整训练的 `result.json` 中，`crosscam_coverage` 记录训练期间符合条件的样本数和占比。第 100 轮在输出目录暂存实际训练输入，用同一份张量重算 BN 统计量；最大的 VesslReID 数据集约需额外 11.1 GB 临时空间。训练成功后释放这份暂存。

## 五个数据集的论文结果

下表是已完成的服务器实验，指标单位为百分比。warship 的 272 个训练身份均只对应一个摄像头，按同一配对规则，所有训练批次的跨摄像头辅助损失均为零；该行采用已验证的 D08 无扰动结果。

| 数据集 | 有效训练文本 / 训练图 | mAP | Rank-1 | Rank-5 | Rank-10 | mINP | 有效查询 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CMshipReID | 1899/2054 | 75.20 | 96.74 | 97.83 | 98.91 | 39.07 | 92 |
| ship_datasets | 2852/2853 | 68.13 | 87.88 | 95.96 | 98.99 | 32.02 | 99 |
| ShipReID-2400 | 8636/8781 | 21.23 | 25.26 | 42.97 | 55.09 | 10.62 | 875 |
| VesslReID | 18794/18794 | 73.77 | 80.73 | 92.57 | 96.21 | 49.42 | 1292 |
| warship | 4482/4482 | 69.74 | 83.57 | 90.00 | 92.86 | 41.32 | 140 |

五集等权 mAP 为 **61.61%**，按 2,498 个有效查询加权的 mAP 为 **54.97%**。

## 环境与来源

同步后可运行 `python -m unittest discover -v`，用 CPU 核对调度切换、同摄像头负样本的评估规则、内置权重及纯图像推理模型的保存重载。此检查无需数据集。

原服务器使用 Ubuntu、单张 RTX 3090、Python 3.10.19 和 PyTorch 2.9.0+cu130。已有的 `cuda13` 可直接使用。新环境可以参考 `requirements.txt`；更换 PyTorch、CUDA、图像解码库或硬件可能影响数值。

工程内置 torchvision 的 ImageNet-1K V1 RegNet-Y-1.6GF 预训练权重。SHA256 为 `b11a554e863a98369342ff145b79bc0e97469856922b4229c365c11911d7f649`。[原始权重来源](https://download.pytorch.org/models/regnet_y_1_6gf-b11a554e.pth)

图像网络源于 NIReID。本包包含 D08 的模型、训练、评估及最终 crosscam 实验的特征扰动逻辑。[NIReID 原项目](https://github.com/xiaolai-sqlai/NIReID)
