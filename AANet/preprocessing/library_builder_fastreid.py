# preprocessing/library_builder_fastreid.py
import os  #
import torch
import torch.nn as nn
import time
from collections import defaultdict
from PIL import Image
from torchvision import transforms
from pathlib import Path


class FastReIDFeatureExtractor(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        try:
            from fastreid.config import get_cfg
            from fastreid.modeling.backbones.resnet import build_resnet_backbone

            self.cfg = get_cfg()
            self.cfg.defrost()

            self.cfg.MODEL.BACKBONE.NAME = "build_resnet_backbone"
            self.cfg.MODEL.BACKBONE.DEPTH = "50x"
            self.cfg.MODEL.BACKBONE.LAST_STRIDE = 1
            self.cfg.MODEL.BACKBONE.PRETRAIN = pretrained
            self.cfg.MODEL.BACKBONE.WITH_IBN = False
            self.cfg.MODEL.BACKBONE.NORM = "BN"

            if pretrained:
                pretrain_path = "E:\pre_weights\resnet50-19c8e357.pth"
                if os.path.exists(pretrain_path):
                    self.cfg.MODEL.BACKBONE.PRETRAIN_PATH = pretrain_path

            self.cfg.freeze()

            self.backbone = build_resnet_backbone(self.cfg)

        except ImportError as e:
            raise

    def forward(self, x):
        features = self.backbone(x)

        if isinstance(features, dict):
            for key in ['res5', 'global_feat', 'features']:
                if key in features:
                    return features[key]
            return list(features.values())[0]
        return features


def build_instance_library_fastreid(samples, text_features_path, output_dir, image_size=(192, 384), gpu_id='0'):

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    text_features_dict = _load_text_features_safe(text_features_path)

    model = FastReIDFeatureExtractor(pretrained=True)
    model = model.to(device)
    model.eval()


    all_original_ids = set()
    for sample in samples:
        all_original_ids.add(sample['person_id'])

    sorted_ids = sorted(list(all_original_ids))

    id_mapping = {original_id: idx for idx, original_id in enumerate(sorted_ids)}

    # for original_id, mapped_id in list(id_mapping.items())[:5]:
    #     print(f"  {original_id} -> {mapped_id}")

    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    id_groups = defaultdict(list)
    for sample in samples:
        original_id = sample['person_id']
        mapped_id = id_mapping[original_id]
        id_groups[mapped_id].append(sample)

    instance_library = {}
    total_ids = len(id_groups)

    with torch.no_grad():
        for idx, (mapped_id, id_samples) in enumerate(id_groups.items()):
            if idx % 20 == 0:
                print(f"loading: {idx}/{total_ids} (ID: {mapped_id})")

            view_images = _process_single_id(mapped_id, id_samples, text_features_dict)

            _extract_features_fastreid(mapped_id, view_images, instance_library, transform, model, device)

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    library_path = output_dir_path / "instance_library.pt"

    torch.save(instance_library, library_path, _use_new_zipfile_serialization=False)

    print(f"\n The instance library is completed!")
    print(f"save path: {library_path}")
    print(f"Total ID count: {total_ids}")
    print(f"ID range: 0 ~ {total_ids - 1}")

    print(f"\n Instance library statistics:")
    total_instances = 0
    for pid in range(total_ids):
        if pid in instance_library:
            features = instance_library[pid]
            valid = sum(1 for f in features if f is not None)
            total_instances += valid
    print(f"Total feature instances: {total_instances}")
    print(f"Average number of views per ID: {total_instances / total_ids:.2f}")

    return str(library_path)


def _extract_features_fastreid(pid, view_images, instance_library, transform, model, device):
    if pid not in instance_library:
        instance_library[pid] = [None] * 4

    for view_idx, img_path in enumerate(view_images):
        if img_path is None:
            continue

        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            feature_maps = model(img_tensor)
            instance_library[pid][view_idx] = feature_maps.cpu()
        except Exception as e:
            print(f"Processing failed {img_path}: {e}")


def _process_single_id(pid, id_samples, text_features_dict):
    view_images = [None] * 4
    used_views = set()

    for sample in id_samples:
        if len(used_views) == 4:
            break

        view_idx = _get_view_from_text_features(sample['filename'], text_features_dict)
        if view_idx not in used_views and 0 <= view_idx < 4:
            view_images[view_idx] = sample['filepath']
            used_views.add(view_idx)

    available = [s for s in id_samples if s['filepath'] not in view_images]
    for view_idx in range(4):
        if view_images[view_idx] is None:
            if available:
                view_images[view_idx] = available.pop(0)['filepath']
            elif id_samples:
                view_images[view_idx] = id_samples[0]['filepath']

    return view_images


def _get_view_from_text_features(filename, text_features_dict):
    if text_features_dict is None or filename not in text_features_dict:
        return 0

    try:
        text_feat = text_features_dict[filename]
        if len(text_feat) >= 12:
            view_info = text_feat[8:12]
            return torch.argmax(view_info).item()
    except:
        pass

    return 0


def _load_text_features_safe(text_features_path):
    if not text_features_path or not os.path.exists(text_features_path):
        return None

    print(f"Load text features: {text_features_path}")
    try:
        return torch.load(text_features_path, map_location='cpu', weights_only=True)
    except (RuntimeError, TypeError):
        try:
            return torch.load(text_features_path, map_location='cpu', weights_only=False)
        except Exception as e:
            print(f"Loading failed: {e}")
            return None