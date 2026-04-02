# encoding: utf-8


import torch
from torch import nn
import torch.nn.functional as F
import os
import numpy as np

from fastreid.config import configurable
from fastreid.modeling.backbones import build_backbone
from fastreid.modeling.heads import build_heads
from fastreid.modeling.losses import *
from AANet.Structural_association_mining import StructuralAssociationMining
from .build import META_ARCH_REGISTRY


@META_ARCH_REGISTRY.register()
class BaselineWithStructuralMining(nn.Module):
    """
    Baseline architecture with structural relation mining, temporal association reinforcement and text features.
    This interface is experimental.
    """

    @configurable
    def __init__(
            self,
            *,
            backbone,
            heads,
            pixel_mean,
            pixel_std,
            structural_module_h=None,
            structural_module_w=None,
            temporal_module=None,
            loss_kwargs=None,
            use_text_features=False
    ):
        """
        NOTE: this interface is experimental.
        Contains the following components:
        1. Per-image feature extraction (aka backbone)
        2. Structural relation mining module (vertical + horizontal)
        3. Temporal association reinforcement module
        4. Text feature integration
        5. Per-image feature aggregation and loss computation
        """
        super().__init__()
        # backbone
        self.backbone = backbone

        self.structural_module_h = structural_module_h
        self.structural_module_w = structural_module_w

        self.temporal_module = temporal_module

        # head
        self.heads = heads

        self.loss_kwargs = loss_kwargs
        self.use_text_features = use_text_features

        if use_text_features:
            self.text_features_cache = {}
            self.text_features_dir = loss_kwargs.get('text_features_dir', './text_features')

        self.register_buffer('pixel_mean', torch.Tensor(pixel_mean).view(1, -1, 1, 1), False)
        self.register_buffer('pixel_std', torch.Tensor(pixel_std).view(1, -1, 1, 1), False)

    @classmethod
    def from_config(cls, cfg):
        """
        NOTE: this interface is experimental.
        """
        backbone = build_backbone(cfg)
        heads = build_heads(cfg)

        use_text_features = False
        text_features_dir = './text_features'

        if hasattr(cfg.MODEL, 'USE_TEXT_FEATURES'):
            use_text_features = cfg.MODEL.USE_TEXT_FEATURES
        elif 'USE_TEXT_FEATURES' in cfg.MODEL:
            use_text_features = cfg.MODEL.USE_TEXT_FEATURES

        if hasattr(cfg.MODEL, 'TEXT_FEATURES_DIR'):
            text_features_dir = cfg.MODEL.TEXT_FEATURES_DIR
        elif 'TEXT_FEATURES_DIR' in cfg.MODEL:
            text_features_dir = cfg.MODEL.TEXT_FEATURES_DIR

        structural_module_h = None
        structural_module_w = None

        temporal_module = None

        use_structural_loss = False
        weight_h = 0.55
        weight_w = 0.45
        structural_weight = 0.0


        use_temporal_loss = False
        temporal_weight = 0.0
        temporal_module_path = None

        if hasattr(cfg.MODEL, 'STRUCTURAL_RELATION'):
            use_structural_loss = getattr(cfg.MODEL.STRUCTURAL_RELATION, 'ENABLED', False)
            num_stripes = getattr(cfg.MODEL.STRUCTURAL_RELATION, 'NUM_STRIPES', 6)
            weight_h = getattr(cfg.MODEL.STRUCTURAL_RELATION, 'WEIGHT_H', 0.55)
            weight_w = getattr(cfg.MODEL.STRUCTURAL_RELATION, 'WEIGHT_W', 0.45)
            structural_weight = getattr(cfg.MODEL.STRUCTURAL_RELATION, 'WEIGHT', 0.1)
            use_text_features_in_structural = getattr(cfg.MODEL.STRUCTURAL_RELATION, 'USE_TEXT_FEATURES',
                                                      use_text_features)

            if use_structural_loss:
                structural_module_h = StructuralAssociationMining(
                    in_channels=2048,
                    local_conv_out_channels=256,
                    num_stripes=num_stripes,
                    num_classes=cfg.MODEL.HEADS.NUM_CLASSES,
                    use_text_features=use_text_features_in_structural
                )

                structural_module_w =StructuralAssociationMining(
                    in_channels=2048,
                    local_conv_out_channels=256,
                    num_stripes=num_stripes,
                    num_classes=cfg.MODEL.HEADS.NUM_CLASSES,
                    use_text_features=use_text_features_in_structural
                )

        if hasattr(cfg.MODEL, 'TEMPORAL_ASSOCIATION'):
            use_temporal_loss = getattr(cfg.MODEL.TEMPORAL_ASSOCIATION, 'ENABLED', False)
            temporal_weight = getattr(cfg.MODEL.TEMPORAL_ASSOCIATION, 'WEIGHT', 0.1)
            temporal_module_path = getattr(cfg.MODEL.TEMPORAL_ASSOCIATION, 'INSTANCE_LIBRARY_PATH', None)
            num_stripes_list = getattr(cfg.MODEL.TEMPORAL_ASSOCIATION, 'NUM_STRIPES_LIST', [2, 4, 6])
            num_views = getattr(cfg.MODEL.TEMPORAL_ASSOCIATION, 'NUM_VIEWS', 4)

            if use_temporal_loss:
                if hasattr(cfg.MODEL.BACKBONE, 'FEAT_DIM'):
                    feat_dim = cfg.MODEL.BACKBONE.FEAT_DIM
                else:
                    input_h, input_w = cfg.INPUT.SIZE_TRAIN
                    feat_h = input_h // 16
                    feat_w = input_w // 16
                    feat_dim = (2048, feat_h, feat_w)  # (C, H, W)

                try:
                    from AANet.Temporal_association_reinforcement import AssociationForgettingModule
                    temporal_module = AssociationForgettingModule(
                        num_classes=cfg.MODEL.HEADS.NUM_CLASSES,
                        num_views=num_views,
                        feature_dim=feat_dim,
                        num_stripes_list=num_stripes_list,
                        instance_library_path=temporal_module_path
                    )
                    print("TAR module initialization complete")
                except ImportError as e:
                    print(f" Unable to import the TAR module: {e}")
                    use_temporal_loss = False

        return {
            'backbone': backbone,
            'heads': heads,
            'structural_module_h': structural_module_h,
            'structural_module_w': structural_module_w,
            'temporal_module': temporal_module,
            'pixel_mean': cfg.MODEL.PIXEL_MEAN,
            'pixel_std': cfg.MODEL.PIXEL_STD,
            'use_text_features': use_text_features,
            'loss_kwargs': {
                'loss_names': cfg.MODEL.LOSSES.NAME,
                'use_structural_loss': use_structural_loss,
                'structural_weight_h': weight_h,
                'structural_weight_w': weight_w,
                'structural_weight': structural_weight,
                'use_temporal_loss': use_temporal_loss,
                'temporal_weight': temporal_weight,
                'text_features_dir': text_features_dir,
                'ce': {
                    'eps': cfg.MODEL.LOSSES.CE.EPSILON,
                    'alpha': getattr(cfg.MODEL.LOSSES.CE, 'ALPHA', 0.0),
                    'scale': cfg.MODEL.LOSSES.CE.SCALE
                },
                'tri': {
                    'margin': cfg.MODEL.LOSSES.TRI.MARGIN,
                    'norm_feat': cfg.MODEL.LOSSES.TRI.NORM_FEAT,
                    'hard_mining': cfg.MODEL.LOSSES.TRI.HARD_MINING,
                    'scale': cfg.MODEL.LOSSES.TRI.SCALE
                }
            }
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def _load_text_features(self, img_paths):
        if not self.use_text_features:
            return None

        if not hasattr(self, '_all_text_features_dict'):
            try:
                if os.path.exists(self.text_features_dir):
                    self._all_text_features_dict = torch.load(self.text_features_dir, map_location='cpu')
                    print(f"Text Features: Loaded dictionary successfully, containing {len(self._all_text_features_dict)} features")
                else:
                    print(f" Text Features: File does not exist: {self.text_features_dir}")
                    self._all_text_features_dict = {}
            except Exception as e:
                print(f" Text Features: Failed to load: {e}")
                self._all_text_features_dict = {}

        text_features = []
        unmatched_files = []

        for i, img_path in enumerate(img_paths):
            if not isinstance(img_path, str):
                zero_feat = torch.zeros(15)
                text_features.append(zero_feat)
                unmatched_files.append(f"非字符串路径: {type(img_path)}")
                continue

            img_name = os.path.basename(img_path)

            if img_name in self.text_features_cache:
                text_features.append(self.text_features_cache[img_name])
            else:
                if img_name in self._all_text_features_dict:
                    text_feat = self._all_text_features_dict[img_name]

                    if isinstance(text_feat, torch.Tensor):
                        text_feat = text_feat.flatten()
                        if text_feat.numel() != 15:
                            if text_feat.numel() > 15:
                                text_feat = text_feat[:15]
                            elif text_feat.numel() < 15:
                                padding = torch.zeros(15 - text_feat.numel())
                                text_feat = torch.cat([text_feat, padding])
                        text_feat = text_feat.view(15)
                    else:
                        text_feat = torch.tensor(text_feat, dtype=torch.float32).flatten()
                        if text_feat.numel() != 15:
                            if text_feat.numel() > 15:
                                text_feat = text_feat[:15]
                            else:
                                padding = torch.zeros(15 - text_feat.numel())
                                text_feat = torch.cat([text_feat, padding])
                        text_feat = text_feat.view(15)

                    self.text_features_cache[img_name] = text_feat
                    text_features.append(text_feat)
                else:
                    print(f"Text features for image '{img_name}' not found, using zero vector")
                    zero_feat = torch.zeros(15)
                    self.text_features_cache[img_name] = zero_feat
                    text_features.append(zero_feat)
                    unmatched_files.append(img_name)

        if unmatched_files and len(unmatched_files) > 0:
            print(f"  Unmatched Files (Top 5): {unmatched_files[:5]}")

        if text_features:
            return torch.stack(text_features).to(self.device)
        return None

    def forward(self, batched_inputs):
        """
        NOTE: this interface is experimental.
        """
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images)  # [batch, 2048, H, W]

        text_features = None
        if self.use_text_features:
            if isinstance(batched_inputs, dict):
                if 'img_paths' in batched_inputs:
                    img_paths = batched_inputs['img_paths']
                    text_features = self._load_text_features(img_paths)
                elif 'text_features' in batched_inputs:
                    text_features = batched_inputs['text_features'].to(self.device)
                    print(f"Directly use the provided text features, shape: {text_features.shape}")
                    if text_features.dim() == 1:
                        text_features = text_features.unsqueeze(0)
                    if text_features.size(1) != 15:
                        if text_features.size(1) > 15:
                            text_features = text_features[:, :15]
                        else:
                            padding = torch.zeros(text_features.size(0), 15 - text_features.size(1),
                                                  device=text_features.device)
                            text_features = torch.cat([text_features, padding], dim=1)
                else:
                    print("Path to file not found or text features not found")
                    batch_size = features.shape[0]
                    text_features = torch.zeros(batch_size, 15, device=features.device)

        if self.training:
            assert "targets" in batched_inputs, "Person ID annotation are missing in training!"
            targets = batched_inputs["targets"]

            if targets.sum() < 0:
                targets.zero_()

            processed_features = features
            temporal_loss = torch.tensor(0.0, device=features.device)

            if self.temporal_module is not None and self.loss_kwargs.get('use_temporal_loss', False):
                try:
                    temporal_text_features = text_features
                    if temporal_text_features is None:
                        temporal_text_features = torch.zeros(features.size(0), 15, device=features.device)


                    processed_features, temporal_loss = self.temporal_module(
                        features, targets, temporal_text_features, split_mode='W'
                    )

                except Exception as e:
                    print(f"Temporal association module failed to run: {e}")
                    processed_features = features

            structural_outputs = {}
            if self.structural_module_h is not None and self.structural_module_w is not None:
                h_output = self.structural_module_h(
                    features, targets, direction='height', text_features=text_features)

                if isinstance(h_output, tuple) and len(h_output) == 2:
                    (final_feat_list_h, logits_local_rest_list_h, logits_local_list_h,
                     logits_rest_list_h, logits_global_list_h), text_outputs_h = h_output
                    if text_outputs_h is not None:
                        text_feat_h, text_logits_local_rest_h, text_logits_local_h, text_logits_rest_h = text_outputs_h
                    else:
                        text_feat_h = text_logits_local_rest_h = text_logits_local_h = text_logits_rest_h = None
                else:
                    (final_feat_list_h, logits_local_rest_list_h, logits_local_list_h,
                     logits_rest_list_h, logits_global_list_h) = h_output
                    text_feat_h = text_logits_local_rest_h = text_logits_local_h = text_logits_rest_h = None

                w_output = self.structural_module_w(
                    features, targets, direction='width', text_features=text_features)

                if isinstance(w_output, tuple) and len(w_output) == 2:
                    (final_feat_list_w, logits_local_rest_list_w, logits_local_list_w,
                     logits_rest_list_w, logits_global_list_w), text_outputs_w = w_output
                    if text_outputs_w is not None:
                        text_feat_w, text_logits_local_rest_w, text_logits_local_w, text_logits_rest_w = text_outputs_w
                    else:
                        text_feat_w = text_logits_local_rest_w = text_logits_local_w = text_logits_rest_w = None
                else:
                    (final_feat_list_w, logits_local_rest_list_w, logits_local_list_w,
                     logits_rest_list_w, logits_global_list_w) = w_output
                    text_feat_w = text_logits_local_rest_w = text_logits_local_w = text_logits_rest_w = None

                structural_outputs = {
                    'h': {
                        'final_features': final_feat_list_h,
                        'logits_local_rest': logits_local_rest_list_h,
                        'logits_local': logits_local_list_h,
                        'logits_rest': logits_rest_list_h,
                        'logits_global': logits_global_list_h,
                        'text_feat': text_feat_h,
                        'text_logits_local_rest': text_logits_local_rest_h,
                        'text_logits_local': text_logits_local_h,
                        'text_logits_rest': text_logits_rest_h,
                    },
                    'w': {
                        'final_features': final_feat_list_w,
                        'logits_local_rest': logits_local_rest_list_w,
                        'logits_local': logits_local_list_w,
                        'logits_rest': logits_rest_list_w,
                        'logits_global': logits_global_list_w,
                        'text_feat': text_feat_w,
                        'text_logits_local_rest': text_logits_local_rest_w,
                        'text_logits_local': text_logits_local_w,
                        'text_logits_rest': text_logits_rest_w,
                    },
                    'text_features': text_features
                }

            main_outputs = self.heads(processed_features, targets)

            losses = self.losses(main_outputs, targets, structural_outputs, temporal_loss)

            return losses

        else:

            processed_features = features
            if self.temporal_module is not None and self.loss_kwargs.get('use_temporal_loss', False):
                try:
                    test_text_features = None
                    if self.use_text_features and isinstance(batched_inputs, dict):
                        if 'img_paths' in batched_inputs:
                            img_paths = batched_inputs['img_paths']
                            test_text_features = self._load_text_features(img_paths)
                        elif 'text_features' in batched_inputs:
                            test_text_features = batched_inputs['text_features'].to(self.device)
                            if test_text_features.dim() == 1:
                                test_text_features = test_text_features.unsqueeze(0)
                            if test_text_features.size(1) != 15:
                                if test_text_features.size(1) > 15:
                                    test_text_features = test_text_features[:, :15]
                                else:
                                    padding = torch.zeros(test_text_features.size(0), 15 - test_text_features.size(1),
                                                          device=test_text_features.device)
                                    test_text_features = torch.cat([test_text_features, padding], dim=1)
                    test_labels = None
                    if isinstance(batched_inputs, dict) and 'targets' in batched_inputs:
                        test_labels = batched_inputs['targets']
                    else:
                        test_labels = torch.zeros(processed_features.size(0), dtype=torch.long,
                                                  device=processed_features.device)
                    enhanced = self.temporal_module.enhance_test_features(
                        features,
                        test_labels,
                        test_text_features,
                        split_mode='W'
                    )


                    if torch.is_tensor(enhanced) and not torch.isnan(enhanced).any() and not torch.isinf(
                            enhanced).any():
                        processed_features = enhanced
                    else:
                        print("Enhanced features contain NaN/Inf, use original features")
                except Exception as e:
                    print(f"Test mode TAR fails: {e}")


            structural_outputs = {}
            if self.structural_module_h is not None and self.structural_module_w is not None:
                test_text_features = None
                if self.use_text_features and isinstance(batched_inputs, dict):
                    if 'img_paths' in batched_inputs:
                        img_paths = batched_inputs['img_paths']
                        test_text_features = self._load_text_features(img_paths)
                    elif 'text_features' in batched_inputs:
                        test_text_features = batched_inputs['text_features'].to(self.device)
                        if test_text_features.dim() == 1:
                            test_text_features = test_text_features.unsqueeze(0)
                        if test_text_features.size(1) != 15:
                            if test_text_features.size(1) > 15:
                                test_text_features = test_text_features[:, :15]
                            else:
                                padding = torch.zeros(test_text_features.size(0), 15 - test_text_features.size(1),
                                                      device=test_text_features.device)
                                test_text_features = torch.cat([test_text_features, padding], dim=1)

                final_feat_list_h = self.structural_module_h(
                    features, direction='height', text_features=test_text_features)
                final_feat_list_w = self.structural_module_w(
                    features, direction='width', text_features=test_text_features)
                structural_outputs = {
                    'h': {'final_features': final_feat_list_h},
                    'w': {'final_features': final_feat_list_w}
                }

            main_features = self.heads(processed_features)

            if isinstance(main_features, dict):
                if 'features' in main_features:
                    main_features = main_features['features']
                elif 'bn_features' in main_features:
                    main_features = main_features['bn_features']
                else:
                    for value in main_features.values():
                        if torch.is_tensor(value):
                            main_features = value
                            break

            if (torch.is_tensor(main_features) and
                    main_features.dim() == 2 and
                    structural_outputs and
                    'h' in structural_outputs and
                    'w' in structural_outputs):
                h_features = structural_outputs['h'].get('final_features', [])
                w_features = structural_outputs['w'].get('final_features', [])
                if h_features and w_features and len(h_features) > 0 and len(w_features) > 0:
                    structural_feat_h = h_features[0]
                    structural_feat_w = w_features[0]
                    if (isinstance(structural_feat_h, torch.Tensor) and
                            structural_feat_h.dim() == 2 and
                            isinstance(structural_feat_w, torch.Tensor) and
                            structural_feat_w.dim() == 2 and
                            main_features.size(0) == structural_feat_h.size(0) and
                            main_features.size(0) == structural_feat_w.size(0)):
                        fused_feat = torch.cat([
                            main_features,
                            structural_feat_h,
                            structural_feat_w
                        ], dim=1)
                        return fused_feat
            return main_features

    def preprocess_image(self, batched_inputs):
        """
        Normalize and batch the input images.
        NOTE: this interface is experimental.
        """
        if isinstance(batched_inputs, dict):
            images = batched_inputs['images']
        elif isinstance(batched_inputs, torch.Tensor):
            images = batched_inputs
        else:
            raise TypeError("batched_inputs must be dict or torch.Tensor, but get {}".format(type(batched_inputs)))

        if images.device != self.device:
            images = images.to(self.device)

        images.sub_(self.pixel_mean).div_(self.pixel_std)
        return images

    def losses(self, outputs, gt_labels, structural_outputs=None, temporal_loss=None):
        """
        Compute loss from modeling's outputs.
        NOTE: this interface is experimental.
        """
        pred_class_logits = outputs['pred_class_logits'].detach()
        cls_outputs = outputs['cls_outputs']
        pred_features = outputs['features']

        log_accuracy(pred_class_logits, gt_labels)

        loss_dict = {}
        loss_names = self.loss_kwargs['loss_names']

        if 'CrossEntropyLoss' in loss_names:
            ce_kwargs = self.loss_kwargs.get('ce', {})
            loss_dict['loss_cls'] = cross_entropy_loss(
                cls_outputs,
                gt_labels,
                ce_kwargs.get('eps', 0.1),
                ce_kwargs.get('alpha', 0.0)
            ) * ce_kwargs.get('scale', 1.0)

        if 'TripletLoss' in loss_names:
            tri_kwargs = self.loss_kwargs.get('tri', {})
            loss_dict['loss_triplet'] = triplet_loss(
                pred_features,
                gt_labels,
                tri_kwargs.get('margin', 0.3),
                tri_kwargs.get('norm_feat', False),
                tri_kwargs.get('hard_mining', True)
            ) * tri_kwargs.get('scale', 1.0)

        if structural_outputs and self.loss_kwargs.get('use_structural_loss', False):
            final_feat_list_h = structural_outputs['h']['final_features']
            logits_local_rest_list_h = structural_outputs['h']['logits_local_rest']
            logits_local_list_h = structural_outputs['h']['logits_local']
            logits_rest_list_h = structural_outputs['h']['logits_rest']
            logits_global_list_h = structural_outputs['h']['logits_global']

            text_feat_h = structural_outputs['h'].get('text_feat')
            text_logits_local_rest_h = structural_outputs['h'].get('text_logits_local_rest')
            text_logits_local_h = structural_outputs['h'].get('text_logits_local')
            text_logits_rest_h = structural_outputs['h'].get('text_logits_rest')

            all_feat_list_h = final_feat_list_h.copy()
            all_logits_local_rest_h = logits_local_rest_list_h.copy()
            all_logits_local_h = logits_local_list_h.copy()
            all_logits_rest_h = logits_rest_list_h.copy()

            if text_feat_h is not None:
                all_feat_list_h.append(text_feat_h)
            if text_logits_local_rest_h is not None:
                all_logits_local_rest_h.append(text_logits_local_rest_h)
            if text_logits_local_h is not None:
                all_logits_local_h.append(text_logits_local_h)
            if text_logits_rest_h is not None:
                all_logits_rest_h.append(text_logits_rest_h)

            T_loss_h = torch.sum(torch.stack([
                triplet_loss(output, gt_labels,
                             self.loss_kwargs.get('tri', {}).get('margin', 0.3),
                             self.loss_kwargs.get('tri', {}).get('norm_feat', False),
                             self.loss_kwargs.get('tri', {}).get('hard_mining', True))
                for output in all_feat_list_h
            ]), dim=0)

            all_logits_h = all_logits_local_rest_h + logits_global_list_h + all_logits_local_h + all_logits_rest_h
            C_loss_h = sum([
                cross_entropy_loss(output, gt_labels,
                                   self.loss_kwargs.get('ce', {}).get('eps', 0.1),
                                   self.loss_kwargs.get('ce', {}).get('alpha', 0.0))
                for output in all_logits_h
            ])

            loss_h = T_loss_h + 2 * C_loss_h

            final_feat_list_w = structural_outputs['w']['final_features']
            logits_local_rest_list_w = structural_outputs['w']['logits_local_rest']
            logits_local_list_w = structural_outputs['w']['logits_local']
            logits_rest_list_w = structural_outputs['w']['logits_rest']
            logits_global_list_w = structural_outputs['w']['logits_global']

            text_feat_w = structural_outputs['w'].get('text_feat')
            text_logits_local_rest_w = structural_outputs['w'].get('text_logits_local_rest')
            text_logits_local_w = structural_outputs['w'].get('text_logits_local')
            text_logits_rest_w = structural_outputs['w'].get('text_logits_rest')

            all_feat_list_w = final_feat_list_w.copy()
            all_logits_local_rest_w = logits_local_rest_list_w.copy()
            all_logits_local_w = logits_local_list_w.copy()
            all_logits_rest_w = logits_rest_list_w.copy()

            if text_feat_w is not None:
                all_feat_list_w.append(text_feat_w)
            if text_logits_local_rest_w is not None:
                all_logits_local_rest_w.append(text_logits_local_rest_w)
            if text_logits_local_w is not None:
                all_logits_local_w.append(text_logits_local_w)
            if text_logits_rest_w is not None:
                all_logits_rest_w.append(text_logits_rest_w)

            T_loss_w = torch.sum(torch.stack([
                triplet_loss(output, gt_labels,
                             self.loss_kwargs.get('tri', {}).get('margin', 0.3),
                             self.loss_kwargs.get('tri', {}).get('norm_feat', False),
                             self.loss_kwargs.get('tri', {}).get('hard_mining', True))
                for output in all_feat_list_w
            ]), dim=0)

            all_logits_w = all_logits_local_rest_w + logits_global_list_w + all_logits_local_w + all_logits_rest_w
            C_loss_w = sum([
                cross_entropy_loss(output, gt_labels,
                                   self.loss_kwargs.get('ce', {}).get('eps', 0.1),
                                   self.loss_kwargs.get('ce', {}).get('alpha', 0.0))
                for output in all_logits_w
            ])

            loss_w = T_loss_w + 2 * C_loss_w

            weight_h = self.loss_kwargs.get('structural_weight_h', 0.55)
            weight_w = self.loss_kwargs.get('structural_weight_w', 0.45)
            structural_loss = weight_h * loss_h + weight_w * loss_w

            structural_weight = self.loss_kwargs.get('structural_weight', 0.1)
            loss_dict['loss_structural'] = structural_loss * structural_weight

        if temporal_loss is not None and self.loss_kwargs.get('use_temporal_loss', False):
            temporal_weight = self.loss_kwargs.get('temporal_weight', 0.1)
            loss_dict['loss_temporal'] = temporal_loss * temporal_weight

        return loss_dict