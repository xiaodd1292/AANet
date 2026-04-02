#!/usr/bin/env python
# encoding: utf-8
"""
train_net_with_records.py
在训练时自动记录每次评估的匹配结果（只保存文件名）
修复模型状态问题 + 每次评估创建编号子文件夹
"""

import sys
import os
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.append('.')

from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from fastreid.utils.checkpoint import Checkpointer


class RecordTrainer(DefaultTrainer):
    """自定义训练器，在评估时记录匹配结果（只保存文件名）"""

    def __init__(self, cfg):
        super().__init__(cfg)
        # 创建主记录目录
        self.records_dir = Path(cfg.OUTPUT_DIR) / "match_records"
        self.records_dir.mkdir(exist_ok=True)

        # 初始化评估计数器（从现有子文件夹中获取最大编号）
        self.eval_counter = self._get_max_eval_number() + 1

    def _get_max_eval_number(self):
        """获取当前最大的评估编号"""
        max_number = 0
        if self.records_dir.exists():
            for item in self.records_dir.iterdir():
                if item.is_dir() and item.name.isdigit():
                    try:
                        num = int(item.name)
                        if num > max_number:
                            max_number = num
                    except ValueError:
                        continue
        return max_number

    @classmethod
    def test(cls, cfg, model, trainer_instance=None):
        """
        重写test方法，在评估后记录匹配结果
        """
        print("\n" + "=" * 60)
        print("🤖 开始模型评估...")
        print("=" * 60)

        # 保存模型原始状态
        was_training = model.training

        try:
            # 调用父类的test方法进行标准评估
            results = super().test(cfg, model)

            # 获取当前模型名称
            if cfg.MODEL.WEIGHTS:
                model_name = Path(cfg.MODEL.WEIGHTS).stem
            else:
                model_name = f"model_{cfg.SOLVER.MAX_EPOCH}"

            print(f"\n📝 正在为模型 {model_name} 记录匹配结果...")

            try:
                # 如果有trainer实例，使用它的计数器
                if trainer_instance is not None:
                    eval_number = trainer_instance.eval_counter
                    trainer_instance.eval_counter += 1
                else:
                    # 如果没有实例，创建临时目录
                    eval_number = 1

                # 记录匹配结果（只保存文件名）
                cls.record_filename_matches_after_eval(cfg, model, model_name, eval_number)
            except Exception as e:
                print(f"⚠️  记录匹配结果时出错: {e}")

            return results

        finally:
            # 确保模型恢复到原来的状态
            if was_training:
                model.train()

    @classmethod
    def record_filename_matches_after_eval(cls, cfg, model, model_name, eval_number):
        """在评估后记录匹配结果（只保存文件名）"""
        from fastreid.data import build_reid_test_loader

        # 保存模型状态
        was_training = model.training

        try:
            # 使用配置文件中的数据集名称
            dataset_name = cfg.DATASETS.NAMES[0] if cfg.DATASETS.NAMES else "Ship"
            print(f"📊 使用数据集: {dataset_name}")

            # 创建当前评估的子文件夹
            eval_dir = Path(cfg.OUTPUT_DIR) / "match_records" / str(eval_number)
            eval_dir.mkdir(parents=True, exist_ok=True)

            print(f"📁 创建评估文件夹: {eval_dir}")

            # 创建记录文件
            record_file = eval_dir / f"{model_name}_matches.txt"
            json_file = eval_dir / f"{model_name}_matches.json"
            summary_file = eval_dir / "评估信息.txt"

            # 构建测试数据加载器
            test_loader, num_query = build_reid_test_loader(cfg, dataset_name=dataset_name)

            # 设置模型为评估模式
            model.eval()

            # 提取特征和收集数据
            features_list = []
            img_paths_list = []

            with torch.no_grad():
                for batch in test_loader:
                    images = batch["images"]

                    # 移动到GPU
                    if torch.cuda.is_available():
                        images = images.cuda()

                    # 提取特征
                    outputs = model(images)

                    # 处理不同类型的输出
                    if isinstance(outputs, dict):
                        if 'features' in outputs:
                            features = outputs['features']
                        elif 'bn_features' in outputs:
                            features = outputs['bn_features']
                        else:
                            # 获取第一个张量
                            for key, value in outputs.items():
                                if torch.is_tensor(value):
                                    features = value
                                    break
                    else:
                        features = outputs

                    # 收集特征
                    features_list.append(features.cpu())

                    # 收集图像路径（关键！）
                    if "img_paths" in batch:
                        img_paths_list.extend(batch["img_paths"])
                    else:
                        # 如果没有路径，尝试从其他字段获取
                        batch_size = images.size(0)
                        if "targets" in batch:
                            # 使用targets作为占位符
                            targets = batch["targets"].cpu().numpy()
                            img_paths_list.extend([f"query_{t}" if i < num_query else f"gallery_{t}"
                                                   for i, t in enumerate(targets)])
                        else:
                            img_paths_list.extend([f"batch_{i}" for i in range(batch_size)])

            # 合并数据
            features = torch.cat(features_list, dim=0)

            # 分割查询集和图库集
            query_features = features[:num_query]
            gallery_features = features[num_query:]

            # 归一化特征
            query_features = torch.nn.functional.normalize(query_features, p=2, dim=1)
            gallery_features = torch.nn.functional.normalize(gallery_features, p=2, dim=1)

            # 计算距离矩阵
            dist_matrix = 1 - torch.mm(query_features, gallery_features.t())
            dist_matrix = dist_matrix.numpy()

            # 获取文件名（去掉路径）
            def get_filename(path):
                """从路径中提取文件名"""
                if isinstance(path, str) and os.path.sep in path:
                    return Path(path).name
                return str(path)

            # 分割查询集和图库集的文件名
            query_filenames = [get_filename(path) for path in img_paths_list[:num_query]]
            gallery_filenames = [get_filename(path) for path in img_paths_list[num_query:]]

            # 记录前10个查询的匹配结果
            num_to_record = min(10, num_query)

            # 1. 保存评估信息文件
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write(f"评估信息\n")
                f.write("=" * 60 + "\n")
                f.write(f"评估编号: {eval_number}\n")
                f.write(f"模型名称: {model_name}\n")
                f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"数据集: {dataset_name}\n")
                f.write(f"查询集数量: {num_query}\n")
                f.write(f"图库集数量: {len(gallery_filenames)}\n")
                f.write("=" * 60 + "\n")
                f.write(f"\n📊 评估指标:\n")
                # 可以在这里添加评估指标（如果有的话）

            # 2. 保存为文本文件（只保存文件名）
            with open(record_file, 'w', encoding='utf-8') as f:
                f.write(f"Ship ReID 图像匹配记录\n")
                f.write("=" * 80 + "\n")
                f.write(f"评估编号: {eval_number}\n")
                f.write(f"模型名称: {model_name}\n")
                f.write(f"记录时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"查询图像数: {num_query}\n")
                f.write(f"图库图像数: {len(gallery_filenames)}\n")
                f.write("=" * 80 + "\n\n")

                for i in range(num_to_record):
                    query_file = query_filenames[i]

                    f.write(f"\n【查询图像 {i + 1}】\n")
                    f.write(f"查询文件: {query_file}\n")
                    f.write("-" * 60 + "\n")
                    f.write("匹配结果（距离由近到远）:\n\n")

                    # 获取排序后的匹配
                    sorted_indices = np.argsort(dist_matrix[i])

                    for rank, idx in enumerate(sorted_indices[:10]):
                        gallery_file = gallery_filenames[idx]
                        distance = dist_matrix[i, idx]

                        f.write(f"{rank + 1:2d}. {gallery_file}\n")
                        f.write(f"    距离: {distance:.6f}\n")

                    f.write("-" * 60 + "\n")

            # 3. 保存为JSON文件（只保存文件名）
            matches_data = []
            for i in range(num_to_record):
                sorted_indices = np.argsort(dist_matrix[i])

                matches = []
                for rank, idx in enumerate(sorted_indices[:10]):
                    matches.append({
                        'rank': rank + 1,
                        'gallery_file': gallery_filenames[idx],
                        'distance': float(dist_matrix[i, idx])
                    })

                matches_data.append({
                    'query_idx': i,
                    'query_file': query_filenames[i],
                    'matches': matches
                })

            json_data = {
                'eval_number': eval_number,
                'model_name': model_name,
                'record_time': datetime.now().isoformat(),
                'num_queries': num_query,
                'num_gallery': len(gallery_filenames),
                'matches_recorded': matches_data
            }

            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)

            # 4. 为每个查询创建单独的文件
            for i in range(num_to_record):
                query_file = query_filenames[i]
                # 清理文件名（去掉扩展名和特殊字符）
                safe_name = query_file.replace('.', '_').replace(' ', '_')
                single_file = eval_dir / f"query_{i + 1}_{safe_name}.txt"

                with open(single_file, 'w', encoding='utf-8') as f:
                    f.write(f"查询图像: {query_file}\n")
                    f.write(f"模型: {model_name}\n")
                    f.write(f"评估编号: {eval_number}\n")
                    f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("=" * 50 + "\n")
                    f.write("前10个匹配图像:\n\n")

                    sorted_indices = np.argsort(dist_matrix[i])

                    for rank, idx in enumerate(sorted_indices[:10]):
                        gallery_file = gallery_filenames[idx]
                        distance = dist_matrix[i, idx]

                        f.write(f"{rank + 1:2d}. {gallery_file}\n")
                        f.write(f"    距离: {distance:.6f}\n")

                print(f"  ✓ 查询{i + 1}: {single_file.name}")

            print(f"\n✅ 匹配记录完成!")
            print(f"📁 评估文件夹: {eval_dir}")
            print(f"📄 主记录文件: {record_file.name}")
            print(f"📊 JSON记录: {json_file.name}")
            print(f"📋 评估信息: {summary_file.name}")
            print(f"📁 单个查询文件: {num_to_record} 个")
            print("=" * 60 + "\n")

        finally:
            # 恢复模型状态
            if was_training:
                model.train()


def setup(args):
    """设置配置 - 使用默认配置"""
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)

    if args.eval_only:
        # 仅评估模式
        cfg.defrost()
        cfg.MODEL.BACKBONE.PRETRAIN = False
        model = RecordTrainer.build_model(cfg)

        Checkpointer(model).load(cfg.MODEL.WEIGHTS)  # 加载训练好的模型

        # 使用自定义的训练器进行评估
        res = RecordTrainer.test(cfg, model)
        return res

    # 训练模式：使用自定义的训练器
    trainer = RecordTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )