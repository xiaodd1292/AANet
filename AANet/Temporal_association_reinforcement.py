#AANet/Temporal_association_reinforcement.py
import torch
import torch.nn as nn
from torch.nn import functional as F
import os


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

        nn.init.normal_(self.conv.weight, mean=0.0, std=0.01)

    def forward(self, x):
        if torch.isnan(x).any() or torch.isinf(x).any():
            safe_output = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device) * 0.5
            return safe_output

        x_mean = x.mean().item()
        x_min = x.min().item()
        x_max = x.max().item()

        x_clamped = torch.clamp(x, min=-100, max=100)

        max_pool = torch.max(x_clamped, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x_clamped, dim=1, keepdim=True)

        if torch.isnan(max_pool).any() or torch.isinf(max_pool).any():
            max_pool = torch.zeros_like(max_pool)

        if torch.isnan(avg_pool).any() or torch.isinf(avg_pool).any():
            avg_pool = torch.zeros_like(avg_pool)

        attn_input = torch.cat([max_pool, avg_pool], dim=1)

        if torch.isnan(attn_input).any() or torch.isinf(attn_input).any():
            attn_input = torch.zeros_like(attn_input)

        try:
            conv_output = self.conv(attn_input)

            if torch.isnan(conv_output).any() or torch.isinf(conv_output).any():

                safe_output = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device) * 0.5
                return safe_output
            conv_output_clamped = torch.clamp(conv_output, min=-10, max=10)

            output = self.sigmoid(conv_output_clamped)

            if torch.isnan(output).any() or torch.isinf(output).any():

                safe_output = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device) * 0.5
                return safe_output

            output_min = output.min().item()
            output_max = output.max().item()

            if output_min < 0 or output_max > 1:
                output = torch.clamp(output, min=0.0, max=1.0)

            return output

        except Exception as e:
            safe_output = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device) * 0.5
            return safe_output


class ChannelAttention(nn.Module):

    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y_avg = self.avg_pool(x).view(b, c)
        y_max = self.max_pool(x).view(b, c)
        y_avg = self.fc(y_avg)
        y_max = self.fc(y_max)
        y = y_avg + y_max
        return y.view(b, c, 1, 1)


class ScaleFusionConv(nn.Module):

    def __init__(self, num_scales, feature_channels):
        super(ScaleFusionConv, self).__init__()
        self.num_scales = num_scales
        self.feature_channels = feature_channels

        self.conv3d = nn.Sequential(
            nn.Conv3d(num_scales, num_scales // 2, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(num_scales // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(num_scales // 2, 1, kernel_size=(3, 3, 3), padding=1),
            nn.Sigmoid()
        )

    def forward(self, stacked_features):
        if stacked_features.dim() == 5:
            num_scales, B, C, H, W = stacked_features.shape

            features_rearranged = stacked_features.permute(1, 0, 2, 3, 4)

            conv_output = self.conv3d(features_rearranged)
            conv_output = conv_output.squeeze(1)

            return conv_output

        return stacked_features.mean(dim=0)


class AssociationForgettingModule(nn.Module):
    def __init__(self, num_classes, num_views, feature_dim, num_stripes_list=[2, 4, 6], instance_library_path=None):
        super(AssociationForgettingModule, self).__init__()

        self.num_classes = num_classes
        self.num_views = num_views
        self.num_stripes_list = num_stripes_list

        if isinstance(feature_dim, (list, tuple)) and len(feature_dim) == 3:
            C, H, W = feature_dim
        elif isinstance(feature_dim, int):
            C = feature_dim
            H, W = 12, 24
        else:
            C, H, W = 2048, 12, 24

        self.feature_dim = (C, H, W)

        self.fusion_threshold = nn.Parameter(torch.tensor(0.5))
        self.view_weights = nn.Parameter(torch.ones(num_views) / num_views)
        self.association_weight = nn.Parameter(torch.tensor(0.5))
        self.forgetting_weight = nn.Parameter(torch.tensor(0.5))

        self.association_basis = nn.Parameter(torch.randn(num_classes, C, H, W) * 0.01)
        self.scale_weights = nn.Parameter(torch.ones(len(num_stripes_list)) / len(num_stripes_list))

        self.update_momentum = 0.7

        self.spatial_attn = SpatialAttention()
        self.channel_attn = ChannelAttention(in_channels=C)

        self.scale_fusion_conv = ScaleFusionConv(
            num_scales=len(num_stripes_list),
            feature_channels=C
        )

        self.instance_library = {}
        if instance_library_path and os.path.exists(instance_library_path):
            try:
                loaded_data = torch.load(instance_library_path, map_location='cpu')

                if isinstance(loaded_data, dict) and 'instance_library' in loaded_data:
                    self.instance_library = loaded_data['instance_library']
                else:
                    self.instance_library = loaded_data

                if self.instance_library:
                    sample_id = list(self.instance_library.keys())[0]
                    if not isinstance(self.instance_library[sample_id], list):
                        self.instance_library[sample_id] = [self.instance_library[sample_id]]
            except Exception as e:
                self.instance_library = {}
        else:
            self.instance_library = {}

        self.association_factors = self.generate_association_factors()

        self.auto_update_factors = True
        self.class_update_count = {}
        self.update_threshold = 3
        self.total_updates = 0

        print(f" Association factor initialization completed: {self.association_factors.shape}")

    def _normalize_feature(self, feature):

        if feature is None:
            return None

        if torch.is_tensor(feature):
            if feature.requires_grad:
                feature = feature.detach()
            if not feature.is_floating_point():
                feature = feature.float()

        if not torch.is_tensor(feature):
            feature = torch.tensor(feature, dtype=torch.float32)

        C_target, H, W = self.feature_dim

        try:
            flat_feature = feature.flatten()

            target_elements = C_target * H * W

            if flat_feature.numel() == target_elements:
                result = flat_feature.reshape(C_target, H, W)
                return result
            elif flat_feature.numel() > target_elements:
                result = flat_feature[:target_elements].reshape(C_target, H, W)
                return result
            else:
                padding = torch.zeros(target_elements - flat_feature.numel(),
                                      dtype=flat_feature.dtype,
                                      device=flat_feature.device)
                result = torch.cat([flat_feature, padding]).reshape(C_target, H, W)
                return result

        except Exception as e:
            current_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            return torch.zeros(self.feature_dim, device=current_device, requires_grad=False)

    def generate_association_factors(self):
        C, H, W = self.feature_dim

        if hasattr(self, 'association_basis'):
            current_device = self.association_basis.device
        else:
            current_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        association_factors = []

        if not self.instance_library:
            if self.association_basis is not None:
                result = self.association_basis[:self.num_classes].detach()
            else:
                result = torch.randn(self.num_classes, C, H, W, device=current_device) * 0.01
            return result.to(current_device)

        with torch.no_grad():
            all_labels = list(self.instance_library.keys())

            for idx, label in enumerate(all_labels[:self.num_classes]):
                view_features = []
                for view in range(self.num_views):
                    if (label in self.instance_library and
                            view < len(self.instance_library[label]) and
                            self.instance_library[label][view] is not None):

                        feat = self._normalize_feature(self.instance_library[label][view])
                        if feat is not None:
                            feat = feat.to(current_device)
                            if feat.requires_grad:
                                feat = feat.detach()
                            view_features.append(feat)

                if view_features:
                    stacked = torch.stack(view_features)  # [V, C, H, W]
                    stat_factor = stacked.mean(dim=0).unsqueeze(0)  # [1, C, H, W]

                    if self.channel_attn.fc[0].weight.device != stat_factor.device:
                        self.channel_attn = self.channel_attn.to(stat_factor.device)

                    channel_weights = self.channel_attn(stat_factor)
                    stat_factor = stat_factor * channel_weights

                    if idx < self.association_basis.size(0):
                        factor = 0.7 * stat_factor.squeeze(0) + 0.3 * self.association_basis[idx].detach()
                    else:
                        factor = stat_factor.squeeze(0)
                else:
                    if idx < self.association_basis.size(0):
                        factor = self.association_basis[idx].detach()
                    else:
                        factor = torch.randn(C, H, W, device=current_device, requires_grad=False)

                factor = factor.to(current_device)
                association_factors.append(factor)

            while len(association_factors) < self.num_classes:
                idx = len(association_factors)
                if idx < self.association_basis.size(0):
                    factor = self.association_basis[idx].detach()
                else:
                    factor = torch.randn(C, H, W, device=current_device, requires_grad=False)
                association_factors.append(factor)

            result = torch.stack(association_factors[:self.num_classes])
            result = result.detach()
            return result.to(current_device)

    def hardest_positive_mining(self, query_feature, label, view):
        try:
            if torch.is_tensor(label):
                label_val = int(label.item())
            else:
                label_val = int(label)

            if torch.is_tensor(view):
                view_val = int(view.item())
            else:
                view_val = int(view)

            if label_val not in self.instance_library:
                return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)

            class_instances = self.instance_library[label_val]
            distances = []
            valid_instances = []

            with torch.no_grad():
                for v, instance in enumerate(class_instances):
                    if v != view_val and instance is not None:
                        instance_norm = self._normalize_feature(instance)
                        if instance_norm is None:
                            continue

                        if instance_norm.requires_grad:
                            instance_norm = instance_norm.detach()

                        instance_norm = instance_norm.to(query_feature.device)

                        query_feature_clean = query_feature.detach()
                        if query_feature_clean.dim() == 4 and query_feature_clean.size(0) == 1:
                            query_norm = query_feature_clean.squeeze(0)
                        elif query_feature_clean.dim() == 3:
                            query_norm = query_feature_clean
                        else:
                            query_norm = query_feature_clean.view(self.feature_dim)

                        query_flat = query_norm.view(1, -1)
                        instance_flat = instance_norm.view(1, -1)

                        cosine_sim = F.cosine_similarity(query_flat, instance_flat, dim=1)
                        distance = 1.0 - cosine_sim.item()

                        distances.append(distance)
                        valid_instances.append(instance_norm)

            if len(distances) == 0:
                return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)

            hardest_positive_idx = torch.argmax(torch.tensor(distances, device=query_feature.device))
            result = valid_instances[hardest_positive_idx]

            if result.requires_grad:
                result = result.detach()
            return result

        except Exception as e:
            return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)

    def easiest_positive_mining(self, query_feature, label, view):
        try:
            if torch.is_tensor(label):
                label_val = int(label.item())
            else:
                label_val = int(label)

            if torch.is_tensor(view):
                view_val = int(view.item())
            else:
                view_val = int(view)

            if label_val not in self.instance_library:
                return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)

            if view_val >= len(self.instance_library[label_val]) or self.instance_library[label_val][view_val] is None:
                return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)

            instance = self.instance_library[label_val][view_val]

            with torch.no_grad():
                instance_norm = self._normalize_feature(instance)

                if instance_norm is None:
                    return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)

                instance_norm = instance_norm.to(query_feature.device)
                if instance_norm.requires_grad:
                    instance_norm = instance_norm.detach()

            return instance_norm

        except Exception as e:
            return torch.zeros(self.feature_dim, device=query_feature.device, requires_grad=False)


    def _single_scale_fusion(self, instance_feature, new_feature, num_stripes, split_mode):

        if torch.isnan(instance_feature).any() or torch.isinf(instance_feature).any():
            print(" _single_scale_fusion: instance_feature including NaN/Inf")
            return instance_feature, new_feature
        if torch.isnan(new_feature).any() or torch.isinf(new_feature).any():
            print(" _single_scale_fusion: new_feature including NaN/Inf")
            return instance_feature, new_feature

        if instance_feature.dim() != 4 or new_feature.dim() != 4:
            raise ValueError(f"Feature dimension error: Instance feature {instance_feature.dim()}D, new feature {new_feature.dim()}D")

        B, C, H, W = instance_feature.shape

        updated_instance = instance_feature.clone()
        updated_new = new_feature.clone()
        threshold = torch.sigmoid(self.fusion_threshold)

        spatial_attn_new = self.spatial_attn(new_feature)
        spatial_attn_inst = self.spatial_attn(instance_feature)

        channel_attn_new = self.channel_attn(new_feature)  # [B, C, 1, 1]
        channel_attn_inst = self.channel_attn(instance_feature)  # [B, C, 1, 1]

        total_attn_new = spatial_attn_new * channel_attn_new  # [B, C, H, W]
        total_attn_inst = spatial_attn_inst * channel_attn_inst  # [B, C, H, W]

        for attn_map, name in [(total_attn_new, "New features total attention"), (total_attn_inst, "Instance features total attention")]:
            if torch.isnan(attn_map).any() or torch.isinf(attn_map).any():
                attn_map = torch.ones_like(attn_map) * 0.5

        fused_stripes_count = 0

        if split_mode == 'H':
            stripe_height = H // num_stripes

            if stripe_height <= 0:
                print(f" _single_scale_fusion: stripe_height={stripe_height} <= 0, Skip fusion")
                return instance_feature, new_feature

            for i in range(num_stripes):
                start, end = i * stripe_height, (i + 1) * stripe_height

                instance_stripe = instance_feature[:, :, start:end, :]
                new_stripe = new_feature[:, :, start:end, :]

                stripe_attn_new = total_attn_new[:, :, start:end, :]
                stripe_attn_inst = total_attn_inst[:, :, start:end, :]

                weighted_instance = instance_stripe * stripe_attn_inst
                weighted_new = new_stripe * stripe_attn_new

                if torch.isnan(weighted_instance).any() or torch.isinf(weighted_instance).any():
                    continue

                if torch.isnan(weighted_new).any() or torch.isinf(weighted_new).any():
                    continue
                try:
                    similarity = F.cosine_similarity(
                        weighted_instance.flatten(1),
                        weighted_new.flatten(1)
                    ).item()

                    if torch.isnan(torch.tensor(similarity)) or torch.isinf(torch.tensor(similarity)):
                        similarity = 1.0
                except Exception as e:
                    similarity = 1.0

                if similarity < threshold:
                    fused_stripes_count += 1

                    denominator = stripe_attn_new + stripe_attn_inst + 1e-8
                    fused_stripe = (weighted_new + weighted_instance) / denominator

                    if torch.isnan(fused_stripe).any() or torch.isinf(fused_stripe).any():
                        continue

                    fused_stripe = torch.clamp(fused_stripe, min=-1e6, max=1e6)

                    updated_instance[:, :, start:end, :] = fused_stripe
                    updated_new[:, :, start:end, :] = fused_stripe

        elif split_mode == 'W':
            stripe_width = W // num_stripes

            if stripe_width <= 0:
                print(f" _single_scale_fusion: stripe_width={stripe_width} <= 0, Skip fusion")
                return instance_feature, new_feature

            for i in range(num_stripes):
                start, end = i * stripe_width, (i + 1) * stripe_width

                instance_stripe = instance_feature[:, :, :, start:end]
                new_stripe = new_feature[:, :, :, start:end]

                stripe_attn_new = total_attn_new[:, :, :, start:end]
                stripe_attn_inst = total_attn_inst[:, :, :, start:end]

                weighted_instance = instance_stripe * stripe_attn_inst
                weighted_new = new_stripe * stripe_attn_new

                try:
                    similarity = F.cosine_similarity(
                        weighted_instance.flatten(1),
                        weighted_new.flatten(1)
                    ).item()
                except:
                    similarity = 1.0

                if similarity < threshold:
                    fused_stripes_count += 1

                    denominator = stripe_attn_new + stripe_attn_inst + 1e-8
                    fused_stripe = (weighted_new + weighted_instance) / denominator

                    if torch.isnan(fused_stripe).any() or torch.isinf(fused_stripe).any():
                        continue

                    fused_stripe = torch.clamp(fused_stripe, min=-1e6, max=1e6)
                    updated_instance[:, :, :, start:end] = fused_stripe
                    updated_new[:, :, :, start:end] = fused_stripe

        else:
            raise ValueError("split_mode must be 'H' or 'W'")

        if torch.isnan(updated_instance).any() or torch.isinf(updated_instance).any():
            return instance_feature, new_feature

        if torch.isnan(updated_new).any() or torch.isinf(updated_new).any():
            return instance_feature, new_feature

        return updated_instance, updated_new

    def feature_fusion(self, instance_feature, new_feature, split_mode='H'):
        if torch.isnan(new_feature).any() or torch.isinf(new_feature).any():
            nan_count = torch.isnan(new_feature).sum().item()
            inf_count = torch.isinf(new_feature).sum().item()

            if nan_count + inf_count > 100:
                print(f" feature_fusion: Detected {nan_count} NaNs, {inf_count} Infs")
                print(f"   feature shape: {new_feature.shape}")

            new_feature = torch.where(
                torch.isnan(new_feature) | torch.isinf(new_feature),
                torch.zeros_like(new_feature),
                new_feature
            )

        if torch.isnan(instance_feature).any() or torch.isinf(instance_feature).any():
            instance_feature = torch.where(
                torch.isnan(instance_feature) | torch.isinf(instance_feature),
                torch.zeros_like(instance_feature),
                instance_feature
            )

        if instance_feature.dtype != new_feature.dtype:
            instance_feature = instance_feature.to(new_feature.dtype)

        if instance_feature.dim() == 3:
            instance_feature = instance_feature.unsqueeze(0)
        elif instance_feature.dim() == 5 and instance_feature.size(1) == 1:
            instance_feature = instance_feature.squeeze(1)

        if new_feature.dim() == 3:
            new_feature = new_feature.unsqueeze(0)

        if instance_feature.dim() != 4 or new_feature.dim() != 4:
            return new_feature, instance_feature

        instance_results = []
        new_results = []

        for num_stripes in self.num_stripes_list:
            updated_inst, updated_new = self._single_scale_fusion(
                instance_feature, new_feature, num_stripes, split_mode
            )
            instance_results.append(updated_inst)
            new_results.append(updated_new)

        if instance_results:
            stacked_instance = torch.stack(instance_results)  # [num_scales, B, C, H, W]
            stacked_new = torch.stack(new_results)

            final_instance = self.scale_fusion_conv(stacked_instance)
            final_new = self.scale_fusion_conv(stacked_new)

            spatial_attn_final = self.spatial_attn(new_feature)
            channel_attn_final = self.channel_attn(new_feature)
            total_attn_final = spatial_attn_final * channel_attn_final

            final_instance = final_instance * (1 - total_attn_final) + final_new * total_attn_final
            final_new = final_new * (1 - total_attn_final) + final_instance * total_attn_final
        else:
            final_instance = instance_feature
            final_new = new_feature

        if final_new.size(0) == 1 and final_instance.size(0) == 1:
            final_new = final_new.squeeze(0)
            final_instance = final_instance.squeeze(0)

        return final_new, final_instance

    def irrelevant_feature_forgetting_loss(self, original_feature_map, updated_feature_map, hardest_positive):
        if hardest_positive is None or torch.all(hardest_positive == 0):
            return torch.tensor(0.0, device=original_feature_map.device)

        hardest_positive = hardest_positive.to(original_feature_map.device)

        if hardest_positive.dim() == 3:
            hardest_positive = hardest_positive.unsqueeze(0)

        if original_feature_map.dim() == 3:
            original_feature_map = original_feature_map.unsqueeze(0)

        if updated_feature_map.dim() == 3:
            updated_feature_map = updated_feature_map.unsqueeze(0)

        original_flat = original_feature_map.view(original_feature_map.size(0), -1)
        updated_flat = updated_feature_map.view(updated_feature_map.size(0), -1)
        hardest_flat = hardest_positive.view(hardest_positive.size(0), -1)

        original_norm = F.normalize(original_flat, p=2, dim=1, eps=1e-8)
        updated_norm = F.normalize(updated_flat, p=2, dim=1, eps=1e-8)
        hardest_norm = F.normalize(hardest_flat, p=2, dim=1, eps=1e-8)

        original_cosine_sim = F.cosine_similarity(original_norm, hardest_norm, dim=1, eps=1e-8)
        updated_cosine_sim = F.cosine_similarity(updated_norm, hardest_norm, dim=1, eps=1e-8)

        original_cosine_sim = torch.clamp(original_cosine_sim, -1.0 + 1e-8, 1.0 - 1e-8)
        updated_cosine_sim = torch.clamp(updated_cosine_sim, -1.0 + 1e-8, 1.0 - 1e-8)

        original_distance = 1.0 - original_cosine_sim
        updated_distance = 1.0 - updated_cosine_sim

        distance_diff = updated_distance - original_distance

        if torch.any(torch.isnan(distance_diff)) or torch.any(torch.isinf(distance_diff)):
            distance_diff = torch.zeros_like(distance_diff)

        loss = F.relu(distance_diff)

        if torch.any(torch.isnan(loss)) or torch.any(torch.isinf(loss)):
            loss = torch.zeros_like(loss)

        mean_loss = loss.mean()
        if torch.isnan(mean_loss) or torch.isinf(mean_loss):
            mean_loss = torch.tensor(0.0, device=loss.device)

        return mean_loss

    def difference_consistency_loss(self, hardest_positive, easiest_positive):
        if hardest_positive is None or easiest_positive is None or \
                torch.all(hardest_positive == 0) or torch.all(easiest_positive == 0):
            return torch.tensor(0.0, device=hardest_positive.device if hardest_positive is not None else
            easiest_positive.device if easiest_positive is not None else torch.device('cpu'))

        hardest_positive = hardest_positive.to(easiest_positive.device)

        if hardest_positive.dim() == 3:
            hardest_positive = hardest_positive.unsqueeze(0)
        if easiest_positive.dim() == 3:
            easiest_positive = easiest_positive.unsqueeze(0)

        hardest_flat = hardest_positive.view(hardest_positive.size(0), -1)
        easiest_flat = easiest_positive.view(easiest_positive.size(0), -1)

        hardest_norm = F.normalize(hardest_flat, p=2, dim=1, eps=1e-8)
        easiest_norm = F.normalize(easiest_flat, p=2, dim=1, eps=1e-8)

        cosine_sim = F.cosine_similarity(hardest_norm, easiest_norm, dim=1, eps=1e-8)

        cosine_sim = torch.clamp(cosine_sim, -1.0 + 1e-8, 1.0 - 1e-8)

        current_distance = 1.0 - cosine_sim

        target_min = torch.tensor(0.1, device=current_distance.device)
        target_max = torch.tensor(0.5, device=current_distance.device)

        lower_penalty = F.relu(target_min - current_distance)
        upper_penalty = F.relu(current_distance - target_max)

        total_penalty = lower_penalty + upper_penalty

        if torch.any(torch.isnan(total_penalty)) or torch.any(torch.isinf(total_penalty)):
            total_penalty = torch.zeros_like(total_penalty)

        mean_penalty = total_penalty.mean()
        if torch.isnan(mean_penalty) or torch.isinf(mean_penalty):
            mean_penalty = torch.tensor(0.0, device=total_penalty.device)

        return mean_penalty

    def instance_association_loss(self, query_feature, hardest_positive, association_factor):
        if hardest_positive is None or association_factor is None or \
                torch.all(hardest_positive == 0):
            return torch.tensor(0.0, device=query_feature.device)

        hardest_positive = hardest_positive.to(query_feature.device)
        association_factor = association_factor.to(query_feature.device)

        if hardest_positive.dim() == 3:
            hardest_positive = hardest_positive.unsqueeze(0)
        if query_feature.dim() == 3:
            query_feature = query_feature.unsqueeze(0)
        if association_factor.dim() == 3:
            association_factor = association_factor.unsqueeze(0)

        query_flat = query_feature.view(query_feature.size(0), -1)
        hardest_flat = hardest_positive.view(hardest_positive.size(0), -1)
        factor_flat = association_factor.view(association_factor.size(0), -1)

        query_norm = F.normalize(query_flat, p=2, dim=1, eps=1e-8)
        hardest_norm = F.normalize(hardest_flat, p=2, dim=1, eps=1e-8)
        factor_norm = F.normalize(factor_flat, p=2, dim=1, eps=1e-8)

        query_loss = 1.0 - F.cosine_similarity(query_norm, factor_norm, dim=1)
        hardest_loss = 1.0 - F.cosine_similarity(hardest_norm, factor_norm, dim=1)

        total_loss = query_loss + hardest_loss
        return total_loss

    def association_factor_constraint_loss(self, association_factor, features, labels):
        if association_factor is None:
            return torch.tensor(0.0, device=features.device)

        association_factor = association_factor.to(features.device)

        if association_factor.dim() == 3:
            association_factor = association_factor.unsqueeze(0)
        if features.dim() == 3:
            features = features.unsqueeze(0)

        features_flat = features.view(features.size(0), -1)
        factor_flat = association_factor.view(association_factor.size(0), -1)

        features_norm = F.normalize(features_flat, p=2, dim=1, eps=1e-8)
        factor_norm = F.normalize(factor_flat, p=2, dim=1, eps=1e-8)

        cosine_dist = 1.0 - F.cosine_similarity(features_norm, factor_norm, dim=1)

        same_class_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()

        loss = torch.sum(same_class_mask * cosine_dist.unsqueeze(1), dim=1)

        return loss

    def calculate_association_loss(self, original_features, hardest_positives, labels):
        batch_size = original_features.size(0)

        if batch_size == 0:
            return torch.tensor(0.0, device=original_features.device)

        valid_labels = []
        valid_factors = []
        valid_indices = []

        for i in range(batch_size):
            label = labels[i].item()
            if label < len(self.association_factors):
                valid_labels.append(label)
                valid_factors.append(self.association_factors[label])
                valid_indices.append(i)

        if not valid_indices:
            return torch.tensor(0.0, device=original_features.device)

        valid_indices_tensor = torch.tensor(valid_indices, device=original_features.device)
        valid_original = original_features[valid_indices_tensor]
        valid_hardest = hardest_positives[valid_indices_tensor]
        valid_labels_tensor = labels[valid_indices_tensor]
        valid_factors_tensor = torch.stack(valid_factors).to(original_features.device)

        instance_losses = []
        for i in range(len(valid_indices)):
            if not torch.all(valid_hardest[i] == 0):
                loss = self.instance_association_loss(
                    valid_original[i],
                    valid_hardest[i],
                    valid_factors_tensor[i]
                )
                instance_losses.append(loss)

        constraint_losses = []
        for i in range(len(valid_indices)):
            loss = self.association_factor_constraint_loss(
                valid_factors_tensor[i],
                valid_original[i],
                valid_labels_tensor[i:i + 1]
            )
            constraint_losses.append(loss)

        if instance_losses:
            instance_loss = torch.cat(instance_losses).mean()
        else:
            instance_loss = torch.tensor(0.0, device=original_features.device)

        if constraint_losses:
            constraint_loss = torch.cat(constraint_losses).mean()
        else:
            constraint_loss = torch.tensor(0.0, device=original_features.device)

        total_loss = instance_loss + constraint_loss
        return total_loss

    def calculate_forgetting_loss(self, original_features, updated_features, hardest_positives, easiest_positives):
        batch_size = original_features.size(0)

        if batch_size == 0:
            return torch.tensor(0.0, device=original_features.device)

        forgetting_losses = []
        for i in range(batch_size):
            if not torch.all(hardest_positives[i] == 0):
                loss = self.irrelevant_feature_forgetting_loss(
                    original_features[i],
                    updated_features[i],
                    hardest_positives[i]
                )
                forgetting_losses.append(loss)

        consistency_losses = []
        for i in range(batch_size):
            if (not torch.all(hardest_positives[i] == 0)) and (not torch.all(easiest_positives[i] == 0)):
                loss = self.difference_consistency_loss(
                    hardest_positives[i],
                    easiest_positives[i]
                )
                consistency_losses.append(loss)

        if forgetting_losses:
            forgetting_loss = torch.stack(forgetting_losses).mean()
            if torch.isnan(forgetting_loss) or torch.isinf(forgetting_loss):
                forgetting_loss = torch.tensor(0.0, device=original_features.device)
        else:
            forgetting_loss = torch.tensor(0.0, device=original_features.device)

        if consistency_losses:
            consistency_loss = torch.stack(consistency_losses).mean()
            if torch.isnan(consistency_loss) or torch.isinf(consistency_loss):
                consistency_loss = torch.tensor(0.0, device=original_features.device)
        else:
            consistency_loss = torch.tensor(0.0, device=original_features.device)

        total_loss = forgetting_loss + consistency_loss

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(0.0, device=original_features.device)

        return total_loss

    def _update_factors_for_classes(self, class_indices):
        if not hasattr(self, 'association_factors') or self.association_factors is None:
            self.association_factors = self.generate_association_factors()
            return

        if not class_indices:
            return

        current_device = self.association_factors.device

        with torch.no_grad():
            new_factors = self.generate_association_factors()

            updated_count = 0
            for class_idx in class_indices:
                if class_idx < len(self.association_factors):
                    old_factor = self.association_factors[class_idx].to(current_device)
                    new_factor = new_factors[class_idx].to(current_device)

                    self.association_factors[class_idx] = (
                            self.update_momentum * old_factor +
                            (1 - self.update_momentum) * new_factor
                    )
                    updated_count += 1


    def forward(self, features, labels, text_features, split_mode='H'):
        batch_size = features.size(0)

        current_device = features.device

        if self.association_basis.device != current_device:
            self.association_basis = self.association_basis.to(current_device)

        if self.channel_attn.fc[0].weight.device != current_device:
            self.channel_attn = self.channel_attn.to(current_device)

        if self.spatial_attn.conv.weight.device != current_device:
            self.spatial_attn = self.spatial_attn.to(current_device)

        if self.scale_fusion_conv.conv3d[0].weight.device != current_device:
            self.scale_fusion_conv = self.scale_fusion_conv.to(current_device)

        if self.association_factors is None:
            self.association_factors = self.generate_association_factors()

        if self.association_factors.device != current_device:
            self.association_factors = self.association_factors.to(current_device)

        if not self.instance_library:
            zero_loss = torch.zeros_like(features).sum() * 0.0
            return features, zero_loss

        if text_features is not None and text_features.dim() == 2:
            if text_features.shape[1] >= 12:
                view_scores = text_features[:, 8:12]
                views = torch.argmax(view_scores, dim=1)
            else:
                views = torch.zeros(batch_size, dtype=torch.long, device=current_device)
        else:
            views = torch.zeros(batch_size, dtype=torch.long, device=current_device)

        hardest_positives = []
        easiest_positives = []

        with torch.no_grad():
            for i in range(batch_size):
                label = labels[i]
                view = views[i]
                query_feature = features[i]

                hardest = self.hardest_positive_mining(query_feature, label, view)
                hardest_positives.append(hardest)

                easiest = self.easiest_positive_mining(query_feature, label, view)
                easiest_positives.append(easiest)


        hardest_tensors = []
        easiest_tensors = []

        for i in range(batch_size):
            if hardest_positives[i] is not None and not torch.all(hardest_positives[i] == 0):
                hardest = hardest_positives[i].to(current_device)
                if hardest.requires_grad:
                    hardest = hardest.detach()
                hardest_tensors.append(hardest)
            else:
                hardest_tensors.append(torch.zeros(self.feature_dim, device=current_device, requires_grad=False))

            if easiest_positives[i] is not None and not torch.all(easiest_positives[i] == 0):
                easiest = easiest_positives[i].to(current_device)
                if easiest.requires_grad:
                    easiest = easiest.detach()
                easiest_tensors.append(easiest)
            else:
                easiest_tensors.append(torch.zeros(self.feature_dim, device=current_device, requires_grad=False))

        hardest_tensors = torch.stack(hardest_tensors)
        easiest_tensors = torch.stack(easiest_tensors)

        updated_classes = set()

        updated_features = []
        fusion_count = 0

        for i in range(batch_size):
            label = labels[i].item()
            view = views[i].item()
            feature = features[i]

            if label in self.instance_library and view < len(self.instance_library[label]):
                instance_feature = self.instance_library[label][view]
                if instance_feature is not None:
                    instance_feature = instance_feature.to(current_device)
                    if instance_feature.requires_grad:
                        instance_feature = instance_feature.detach()

                    original_instance = instance_feature.clone()

                    try:
                        updated_feature, updated_instance = self.feature_fusion(
                            instance_feature, feature, split_mode=split_mode
                        )
                    except Exception as e:
                        print(f"Feature fusion failed: {e}, using the original feature")
                        updated_feature = feature
                        updated_instance = instance_feature

                    updated_features.append(updated_feature)

                    try:
                        diff_norm = torch.norm(original_instance.flatten() - updated_instance.flatten()).item()
                        if diff_norm > 1e-4:
                            updated_classes.add(label)
                    except:
                        updated_classes.add(label)

                    with torch.no_grad():
                        self.instance_library[label][view] = updated_instance.detach().cpu()

                    fusion_count += 1
                else:
                    updated_features.append(feature)
            else:
                if label not in self.instance_library:
                    self.instance_library[label] = [None] * self.num_views
                if view >= len(self.instance_library[label]):
                    self.instance_library[label].extend([None] * (view + 1 - len(self.instance_library[label])))

                with torch.no_grad():
                    self.instance_library[label][view] = feature.detach().cpu()

                updated_features.append(feature)
                updated_classes.add(label)

        updated_features = torch.stack(updated_features)

        if self.auto_update_factors and updated_classes:
            try:
                self._update_factors_for_classes(updated_classes)
                self.total_updates += 1
            except Exception as e:
                print(f"Failed to update the associated factor: {e}")

        similarities = []
        for f, uf in zip(features, updated_features):
            f_flat = f.flatten()
            uf_flat = uf.flatten()
            sim = F.cosine_similarity(f_flat.unsqueeze(0), uf_flat.unsqueeze(0), dim=1).item()
            similarities.append(1 - sim)

        difficulty = torch.tensor(similarities, device=current_device).unsqueeze(1)
        difficulty_weight = F.softmax(difficulty, dim=0).mean()

        try:
            association_loss = self.calculate_association_loss(features, hardest_tensors, labels)
        except Exception as e:
            print(f" Failed to compute the associated loss:: {e}")
            association_loss = torch.tensor(0.0, device=current_device)

        try:
            forgetting_loss = self.calculate_forgetting_loss(features, updated_features, hardest_tensors,
                                                             easiest_tensors)
        except Exception as e:
            print(f" Failed to compute forgetted losses : {e}")
            forgetting_loss = torch.tensor(0.0, device=current_device)


        if torch.isnan(association_loss) or torch.isinf(association_loss):
            association_loss = torch.tensor(0.0, device=current_device)

        if torch.isnan(forgetting_loss) or torch.isinf(forgetting_loss):
            forgetting_loss = torch.tensor(0.0, device=current_device)

        try:
            association_weight_val = torch.sigmoid(self.association_weight)
        except:
            association_weight_val = torch.tensor(0.5, device=current_device)

        try:
            forgetting_weight_val = torch.sigmoid(self.forgetting_weight)
        except:
            forgetting_weight_val = torch.tensor(0.5, device=current_device)

        if torch.isnan(association_weight_val) or torch.isinf(association_weight_val):
            association_weight_val = torch.tensor(0.5, device=current_device)
        if torch.isnan(forgetting_weight_val) or torch.isinf(forgetting_weight_val):
            forgetting_weight_val = torch.tensor(0.5, device=current_device)

        try:
            total_loss = (association_weight_val * association_loss +
                          forgetting_weight_val * forgetting_loss) * difficulty_weight
        except:
            total_loss = torch.tensor(0.0, device=current_device)

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(0.0, device=current_device)

        return updated_features, total_loss

    def calculate_loss(self, features, labels, text_features, split_mode='H'):
        updated_features, total_loss = self.forward(features, labels, text_features, split_mode)
        return total_loss

    def save_instance_library(self, save_path):
        save_data = {
            'instance_library': self.instance_library,
            'association_factors': self.association_factors,
            'total_updates': self.total_updates
        }
        torch.save(save_data, save_path)
        print(f" The instance bank is saved to: {save_path}")

    def load_instance_library(self, load_path):
        if os.path.exists(load_path):
            try:
                data = torch.load(load_path, map_location='cpu')
                if isinstance(data, dict):
                    if 'instance_library' in data:
                        self.instance_library = data['instance_library']
                    if 'association_factors' in data:
                        self.association_factors = data['association_factors']
                    if 'total_updates' in data:
                        self.total_updates = data['total_updates']
                    print(f" The instance bank is loaded: {len(self.instance_library)} categories")
                    return True
                else:
                    self.instance_library = data
                    self.association_factors = self.generate_association_factors()
                    return True
            except Exception as e:
                print(f"Failed to load the instance library: {e}")
                self.instance_library = {}
                self.association_factors = self.generate_association_factors()
                self.total_updates = 0
        return False

    def enhance_test_features(self, features, labels, text_features, split_mode='H'):
        with torch.no_grad():
            batch_size = features.size(0)
            enhanced_features = []

            if not self.instance_library:
                return features

            if text_features is not None and text_features.dim() == 2:
                if text_features.shape[1] >= 12:
                    view_scores = text_features[:, 8:12]
                    views = torch.argmax(view_scores, dim=1)
                else:
                    views = torch.zeros(batch_size, dtype=torch.long, device=features.device)
            else:
                views = torch.zeros(batch_size, dtype=torch.long, device=features.device)

            for i in range(batch_size):
                label = labels[i] if labels is not None else 0
                view = views[i]
                query_feature = features[i]

                instance_feature = self._get_most_similar_instance(query_feature, label, view)

                if instance_feature is not None:
                    try:
                        if instance_feature.dtype != query_feature.dtype:
                            instance_feature = instance_feature.to(query_feature.dtype)


                        enhanced_feature, _ = self.feature_fusion(
                            instance_feature,
                            query_feature,
                            split_mode=split_mode
                        )

                        if enhanced_feature.size(0) == 1:
                            enhanced_feature = enhanced_feature.squeeze(0)

                        enhanced_features.append(enhanced_feature)
                    except Exception as e:
                        print(f"Feature fusion fails, using the original feature: {e}")
                        enhanced_features.append(query_feature)
                else:
                    enhanced_features.append(query_feature)

            return torch.stack(enhanced_features)

    def _get_most_similar_instance(self, query_feature, label, view):
        try:
            if torch.is_tensor(label):
                label_val = int(label.item())
            else:
                label_val = int(label)

            if torch.is_tensor(view):
                view_val = int(view.item())
            else:
                view_val = int(view)

            if label_val not in self.instance_library:
                return None

            class_instances = self.instance_library[label_val]
            best_similarity = -1.0
            best_feature = None

            with torch.no_grad():
                for v, instance in enumerate(class_instances):
                    if instance is not None:
                        instance_norm = self._normalize_feature(instance)
                        if instance_norm is None:
                            continue

                        if instance_norm.requires_grad:
                            instance_norm = instance_norm.detach()

                        instance_norm = instance_norm.to(query_feature.device)

                        if instance_norm.dtype != query_feature.dtype:
                            instance_norm = instance_norm.to(query_feature.dtype)

                        if query_feature.dim() == 4 and query_feature.size(0) == 1:
                            query_norm = query_feature.squeeze(0)
                        elif query_feature.dim() == 3:
                            query_norm = query_feature
                        else:
                            query_norm = query_feature.view(self.feature_dim)

                        if query_norm.dtype != instance_norm.dtype:
                            query_norm = query_norm.to(instance_norm.dtype)

                        query_flat = query_norm.view(1, -1)
                        instance_flat = instance_norm.view(1, -1)
                        cosine_sim = F.cosine_similarity(query_flat, instance_flat, dim=1).item()

                        if cosine_sim > best_similarity:
                            best_similarity = cosine_sim
                            best_feature = instance_norm

            if best_similarity > 0.3:
                return best_feature
            else:
                return None

        except Exception as e:
            print(f"Failed to get the most similar instance: {e}")
            return None