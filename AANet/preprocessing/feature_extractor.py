# AANet/preprocessing/feature_extractor.py
import torch
import json
from PIL import Image
from torchvision import transforms
import os
import argparse
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import glob
from .model import convnext_tiny


class TextFeatureExtractor:
    def __init__(self, device, batch_size=32, weights_dir='./weights'):
        self.device = device
        self.batch_size = batch_size
        self.weights_dir = weights_dir

        self.num_classes_type = 8
        self.num_classes_view = 4
        self.num_classes_good = 3

        self.transform = transforms.Compose([
            transforms.Resize(int(224 * 1.14)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.models = self._load_all_models()

    def _load_all_models(self):
        models = {
            'type': None,
            'view': {},
            'good': {}
        }


        type_model_path = os.path.join(self.weights_dir, 'ship_type.pth')
        if os.path.exists(type_model_path):
            type_model = convnext_tiny(num_classes=self.num_classes_type).to(self.device)
            type_model.load_state_dict(torch.load(type_model_path, map_location=self.device, weights_only=True))
            type_model.eval()
            models['type'] = type_model
        else:
            print(f"[WARN] The type model file does not exist: {type_model_path}")

        model_patterns = {
            'view': os.path.join(self.weights_dir, 'view_*.pth'),
            'good': os.path.join(self.weights_dir, 'good_*.pth')
        }

        for dataset_type, pattern in model_patterns.items():
            model_files = glob.glob(pattern)
            for model_path in model_files:
                filename = os.path.basename(model_path)
                class_str = filename.replace(f'{dataset_type}_', '').replace('.pth', '')
                if class_str:
                    num_classes = len(class_str)
                    model = convnext_tiny(num_classes=num_classes).to(self.device)
                    model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                    model.eval()
                    models[dataset_type][class_str] = model
                    print(f" {class_str} Model loading complete")

        for dataset_type in ['view', 'good']:
            final_path = os.path.join(self.weights_dir, f'ship_{dataset_type}.pth')
            if os.path.exists(final_path):
                num_classes = self.num_classes_view if dataset_type == 'view' else self.num_classes_good
                model = convnext_tiny(num_classes=num_classes).to(self.device)
                model.load_state_dict(torch.load(final_path, map_location=self.device, weights_only=True))
                model.eval()
                models[dataset_type]['final'] = model

        print("[INFO] total Model loading complete")
        return models

    def _batch_predict_type(self, batch_imgs):

        with torch.no_grad():
            batch_imgs = batch_imgs.to(self.device)
            outputs = self.models['type'](batch_imgs)
            probs = torch.softmax(outputs, dim=1)

            one_hots = torch.zeros(len(batch_imgs), self.num_classes_type, device='cpu')
            final_probs = torch.zeros(len(batch_imgs), self.num_classes_type, device='cpu')

            probs_cpu = probs.cpu()
            pred_idxs = probs_cpu.argmax(dim=1)

            one_hots.scatter_(1, pred_idxs.unsqueeze(1), 1)

            row_indices = torch.arange(len(batch_imgs))
            final_probs[row_indices, pred_idxs] = probs_cpu[row_indices, pred_idxs]

            return one_hots, probs_cpu, final_probs

    def _exclusion_predict_batch(self, dataset_type, batch_imgs, threshold=0.7):
        batch_size = len(batch_imgs)
        num_classes = self.num_classes_view if dataset_type == 'view' else self.num_classes_good

        one_hots = torch.zeros(batch_size, num_classes, device='cpu')
        prob_vectors = torch.zeros(batch_size, num_classes, device='cpu')
        final_prob_vectors = torch.zeros(batch_size, num_classes, device='cpu')

        current_classes_list = [list(range(num_classes)) for _ in range(batch_size)]
        active_indices = list(range(batch_size))

        batch_imgs = batch_imgs.to(self.device)

        while active_indices:
            groups = defaultdict(list)
            for idx in active_indices:
                current_classes = current_classes_list[idx]
                class_str = ''.join(str(c) for c in sorted(current_classes))
                groups[class_str].append(idx)

            for class_str, group_indices in groups.items():
                if len(group_indices) == 0:
                    continue

                if class_str == ''.join(str(c) for c in range(num_classes)):
                    model_key = 'final'
                else:
                    model_key = class_str

                if model_key not in self.models[dataset_type]:
                    continue

                model = self.models[dataset_type][model_key]
                group_imgs = batch_imgs[group_indices]

                with torch.no_grad():
                    outputs = model(group_imgs)
                    predicts = torch.softmax(outputs, dim=1)
                    predicts_cpu = predicts.cpu()

                    max_probs, max_idxs = torch.max(predicts_cpu, dim=1)
                    min_idxs = torch.argmin(predicts_cpu, dim=1)

                    new_active_indices = []
                    for i, (orig_idx, max_prob, max_idx, min_idx) in enumerate(zip(
                            group_indices, max_probs, max_idxs, min_idxs)):

                        current_classes = current_classes_list[orig_idx]

                        for j, class_idx in enumerate(current_classes):
                            prob_vectors[orig_idx, class_idx] = predicts_cpu[i, j].item()

                        if max_prob >= threshold:
                            final_class = current_classes[max_idx.item()]
                            one_hots[orig_idx, final_class] = 1
                            final_prob_vectors[orig_idx, final_class] = max_prob.item()
                        else:
                            if len(current_classes) > 2:
                                excluded_class = current_classes[min_idx.item()]
                                current_classes_list[orig_idx] = [c for c in current_classes if c != excluded_class]
                                new_active_indices.append(orig_idx)
                            else:
                                final_class = current_classes[max_idx.item()]
                                one_hots[orig_idx, final_class] = 1
                                final_prob_vectors[orig_idx, final_class] = max_prob.item()

                    active_indices = new_active_indices

        return one_hots, prob_vectors, final_prob_vectors

    def extract_features_batch(self, img_paths):
        batch_imgs = []
        valid_paths = []

        for img_path in img_paths:
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path).convert('RGB')
                    img = self.transform(img)
                    batch_imgs.append(img)
                    valid_paths.append(img_path)
                except Exception as e:
                    print(f"Unable to load image {img_path}: {e}")
                    continue

        if not batch_imgs:
            return {}, {}, {}

        batch_imgs = torch.stack(batch_imgs)

        onehot_type, prob_type, final_prob_type = self._batch_predict_type(batch_imgs)
        onehot_view, prob_view, final_prob_view = self._exclusion_predict_batch('view', batch_imgs)
        onehot_good, prob_good, final_prob_good = self._exclusion_predict_batch('good', batch_imgs)

        results_onehot = {}
        results_prob = {}
        results_final_prob = {}

        for i, img_path in enumerate(valid_paths):
            fname = os.path.basename(img_path)
            total_onehot = torch.cat([onehot_type[i], onehot_view[i], onehot_good[i]])
            total_prob = torch.cat([prob_type[i], prob_view[i], prob_good[i]])
            total_final_prob = torch.cat([final_prob_type[i], final_prob_view[i], final_prob_good[i]])

            results_onehot[fname] = total_onehot
            results_prob[fname] = total_prob
            results_final_prob[fname] = total_final_prob

        return results_onehot, results_prob, results_final_prob


def extract_text_features(samples, output_dir, batch_size=32, weights_dir='./weights'):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    extractor = TextFeatureExtractor(device, batch_size=batch_size, weights_dir=weights_dir)

    img_paths = [sample['filepath'] for sample in samples]

    text_features_onehot = {}
    text_features_prob = {}
    text_features_final_prob = {}

    for i in tqdm(range(0, len(img_paths), batch_size), desc="Extract features"):
        batch_paths = img_paths[i:i + batch_size]

        try:
            batch_onehot, batch_prob, batch_final_prob = extractor.extract_features_batch(batch_paths)
            text_features_onehot.update(batch_onehot)
            text_features_prob.update(batch_prob)
            text_features_final_prob.update(batch_final_prob)
        except Exception as e:
            print(f"Error processing batch {i // batch_size}: {e}")
            continue

    os.makedirs(output_dir, exist_ok=True)

    onehot_path = os.path.join(output_dir, "text_features_onehot.pt")
    prob_path = os.path.join(output_dir, "text_features_prob.pt")
    final_prob_path = os.path.join(output_dir, "text_features_final_prob.pt")

    torch.save(text_features_onehot, onehot_path)
    torch.save(text_features_prob, prob_path)
    torch.save(text_features_final_prob, final_prob_path)

    print(f"[INFO] Feature extraction complete! {len(text_features_onehot)} images are processed")
    print(f"Feature save location: {output_dir}")

    return onehot_path