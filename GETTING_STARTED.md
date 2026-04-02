# Getting Started

## Dataset settings

```bash
dataset_name/
├── bounding_box_train/     
│   ├── 0001_c1s1_000001_01.jpg
│   ├── 0001_c1s2_000002_02.jpg
│   ├── 0002_c2s2_000003_02.jpg
│   └── ...
├── bounding_box_test/      
│   ├── 0001_c1s1_000005_01.jpg
│   ├── 0002_c1s2_000003_04.jpg
│   ├── 0003_c2s2_000003_02.jpg
│   └── ...
├── query/                     
│   ├── 0001_c3s1_000001_01.jpg
│   ├── 0001_c3s2_000002_02.jpg
│   ├── 0002_c4s2_000003_02.jpg
│   └── ...
```


## Training 

we provide the shell scripts to train and evaluate AANet on Warships-ReID.

### Preprocessing

Download our multi-level comparison weights in [BaiduYun](https://pan.baidu.com/s/1QWaaINtlbaCtRjreoPEpMw?pwd=ccmc)and put them in [weights/]. (password：ccmc)

```bash
python AANet/Semantic_association_perception.py
```

### Training 

```
python tools/train_net.py --config-file ./configs/ShipReID/Ship-with-structural.yml MODEL.DEVICE "cuda:0"
```



## acknolegement

This resipotry is based on [fast-reid](https://github.com/JDAI-CV/fast-reid).
