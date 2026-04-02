#AANet/Semantic_association_perception.py

import os
import sys
import argparse
import torch
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastreid.config import get_cfg
from fastreid.data.datasets import DATASET_REGISTRY

from preprocessing.feature_extractor import TextFeatureExtractor
from preprocessing.library_builder_fastreid import build_instance_library_fastreid as build_instance_library


class SemanticPreprocessor:

    def __init__(self, cfg):
        self.cfg = cfg

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.output_dir = Path(cfg.OUTPUT_DIR)
        self.text_features_dir = self.output_dir / "text_features"
        self.instance_libraries_dir = self.output_dir / "instance_libraries"

        self.text_features_dir.mkdir(parents=True, exist_ok=True)
        self.instance_libraries_dir.mkdir(parents=True, exist_ok=True)


    def load_dataset_fastreid(self):
        dataset_name = self.cfg.DATASETS.NAMES[0]

        dataset = DATASET_REGISTRY.get(dataset_name)(
            root=self.cfg.DATASETS.ROOT,
            combine_trainval=self.cfg.DATASETS.COMBINEALL,
        )


        return dataset

    def convert_to_samples(self, dataset):
        samples = []

        if hasattr(dataset, 'train') and dataset.train:
            for img_path, pid, camid in dataset.train:
                if not os.path.isabs(img_path):
                    img_path = os.path.join(dataset.root, img_path)

                samples.append({
                    'filepath': img_path,
                    'filename': os.path.basename(img_path),
                    'person_id': pid,
                    'camera_id': camid,
                    'split': 'train'
                })

        if hasattr(dataset, 'query') and dataset.query:
            for img_path, pid, camid in dataset.query:
                if not os.path.isabs(img_path):
                    img_path = os.path.join(dataset.root, img_path)

                samples.append({
                    'filepath': img_path,
                    'filename': os.path.basename(img_path),
                    'person_id': pid,
                    'camera_id': camid,
                    'split': 'query'
                })

        if hasattr(dataset, 'gallery') and dataset.gallery:
            for img_path, pid, camid in dataset.gallery:
                if not os.path.isabs(img_path):
                    img_path = os.path.join(dataset.root, img_path)

                samples.append({
                    'filepath': img_path,
                    'filename': os.path.basename(img_path),
                    'person_id': pid,
                    'camera_id': camid,
                    'split': 'gallery'
                })

        return samples

    def get_dataset_splits(self, dataset, samples):
        splits = {
            'train': [],
            'val': [],
            'test': []
        }

        filename_to_sample = {s['filename']: s for s in samples}

        if hasattr(dataset, 'train') and dataset.train:
            for img_path, pid, camid in dataset.train:
                filename = os.path.basename(img_path)
                if filename in filename_to_sample:
                    splits['train'].append(filename_to_sample[filename])

        if hasattr(dataset, 'query') and dataset.query:
            for img_path, pid, camid in dataset.query:
                filename = os.path.basename(img_path)
                if filename in filename_to_sample:
                    splits['test'].append(filename_to_sample[filename])

        if hasattr(dataset, 'gallery') and dataset.gallery:
            for img_path, pid, camid in dataset.gallery:
                filename = os.path.basename(img_path)
                if filename in filename_to_sample:
                    splits['test'].append(filename_to_sample[filename])


        return splits

    def extract_text_features(self, samples):

        weights_dir = getattr(self.cfg, 'RRID', {}).get('WEIGHTS_DIR', 'weights')
        weights_dir = Path(weights_dir)

        if not weights_dir.exists():
            print(f"Weight directory does not exist:{weights_dir}")
            return None

        extractor = TextFeatureExtractor(
            device=self.device,
            batch_size=32,
            weights_dir=str(weights_dir)
        )

        img_paths = []
        valid_samples = []

        for sample in samples:
            if os.path.exists(sample['filepath']):
                img_paths.append(sample['filepath'])
                valid_samples.append(sample)

        if not img_paths:
            print("No valid image file")
            return None

        text_features_onehot = {}

        for i in tqdm(range(0, len(img_paths), 32), desc="Extract text features"):
            batch_paths = img_paths[i:i + 32]
            try:
                batch_onehot, _, _ = extractor.extract_features_batch(batch_paths)
                text_features_onehot.update(batch_onehot)
            except Exception as e:
                print(f"Error processing batch {i // 32}: {e}")
                continue

        dataset_name = self.cfg.DATASETS.NAMES[0].lower()
        text_features_output_dir = self.text_features_dir / f"{dataset_name}_text_features"
        text_features_output_dir.mkdir(parents=True, exist_ok=True)

        text_feature_path = text_features_output_dir / "text_features_onehot.pt"
        torch.save(text_features_onehot, text_feature_path)

        print(f"   Total sample size: {len(text_features_onehot)}")
        print(f"   Save path: {text_feature_path}")

        return str(text_feature_path)

    def build_instance_library(self, train_samples, text_feature_path):

        dataset_name = self.cfg.DATASETS.NAMES[0].lower()
        instance_library_output_dir = self.instance_libraries_dir / f"{dataset_name}_instance_library"

        library_path = build_instance_library(
            samples=train_samples,
            text_features_path=text_feature_path,
            output_dir=str(instance_library_output_dir),
            image_size=self.cfg.INPUT.SIZE[::-1],  # (height, width)
            gpu_id='0'
        )

        if library_path:
            print(f" The instance bank is completed")
            print(f"  save path: {library_path}")

        return library_path

    def verify_coverage(self, splits, text_feature_path):

        if not os.path.exists(text_feature_path):
            print("The text feature file does not exist")
            return

        text_features_dict = torch.load(text_feature_path, map_location='cpu', weights_only=True)

        print(f"  Total number of text features: {len(text_features_dict)}")

        for split_name, samples in splits.items():
            if not samples:
                continue

            filenames = [sample['filename'] for sample in samples]
            found_count = sum(1 for fname in filenames if fname in text_features_dict)
            total_count = len(filenames)

            if total_count > 0:
                coverage = found_count / total_count * 100
                print(f"  {split_name.upper()}set: {coverage:.1f}% ({found_count}/{total_count})")

                if coverage < 100:
                    missing = [fname for fname in filenames if fname not in text_features_dict][:3]
                    if missing:
                        print(f"    Missing example: {missing}")
            else:
                print(f"  {split_name.upper()}set: 0 samples")

    def process(self):
        dataset = self.load_dataset_fastreid()

        samples = self.convert_to_samples(dataset)

        if not samples:
            return None, None

        splits = self.get_dataset_splits(dataset, samples)
        text_feature_path = self.extract_text_features(samples)

        if not text_feature_path:
            return None, None

        self.verify_coverage(splits, text_feature_path)

        library_path = self.build_instance_library(splits['train'], text_feature_path)

        if not library_path:
            print("Instance bank build failed!")
            return None, None

        return text_feature_path, library_path


def setup_cfg(args):
    cfg = get_cfg()

    if args.config_file:
        cfg.merge_from_file(args.config_file)

    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir

    if args.dataset:
        cfg.DATASETS.NAMES = (args.dataset,)

    if args.data_root:
        cfg.DATASETS.ROOT = args.data_root

    if args.height and args.width:
        cfg.INPUT.SIZE = [args.width, args.height]

    if args.opts:
        cfg.merge_from_list(args.opts)

    if not hasattr(cfg, 'RRID'):
        from fastreid.config import CfgNode as CN
        cfg.RRID = CN()
        cfg.RRID.WEIGHTS_DIR = args.weights_dir

    cfg.freeze()
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Semantic association-aware preprocessing")

    parser.add_argument("--config-file", default="")
    parser.add_argument("--dataset", default="Ship")
    parser.add_argument("--data-root", default="../datasets")
    parser.add_argument("--output-dir", default="./logs/preprocess")
    parser.add_argument("--weights-dir", default="./weights")
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)

    args = parser.parse_args()

    cfg = setup_cfg(args)

    processor = SemanticPreprocessor(cfg)
    text_feature_path, library_path = processor.process()

    if text_feature_path and library_path:
        print(f"\n Preprocessing completed successfully!")
        print(f"   Text feature path: {text_feature_path}")
        print(f"   Instance bank path: {library_path}")

        config_path = Path(cfg.OUTPUT_DIR) / "preprocess_config.yaml"
        with open(config_path, 'w') as f:
            f.write(f"text_features_path: {text_feature_path}\n")
            f.write(f"instance_library_path: {library_path}\n")


if __name__ == "__main__":
    main()