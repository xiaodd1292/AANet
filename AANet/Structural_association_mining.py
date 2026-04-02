# AANet/Structural_association_mining.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class StructuralAssociationMining(nn.Module):


    def __init__(
            self,
            in_channels=2048,
            local_conv_out_channels=256,
            num_stripes=6,
            num_classes=0,
            use_text_features=False
    ):
        super(StructuralAssociationMining, self).__init__()

        self.in_channels = in_channels
        self.local_conv_out_channels = local_conv_out_channels
        self.num_stripes = num_stripes
        self.num_classes = num_classes
        self.use_text_features = use_text_features

        self.final_feature_dim = local_conv_out_channels

        self.local_6_conv_list = nn.ModuleList()
        self.rest_6_conv_list = nn.ModuleList()
        self.relation_6_conv_list = nn.ModuleList()

        self.local_contrast_6_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        self.contrast_fusion_6 = nn.Sequential(
            nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        self.global_6_max_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_6_rest_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_6_pooling_conv = nn.Sequential(
            nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),  # 3→2
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        for _ in range(num_stripes):
            self.local_6_conv_list.append(nn.Sequential(
                nn.Conv2d(in_channels, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

            self.rest_6_conv_list.append(nn.Sequential(
                nn.Conv2d(in_channels, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

            self.relation_6_conv_list.append(nn.Sequential(
                nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

        self.local_4_conv_list = nn.ModuleList()
        self.rest_4_conv_list = nn.ModuleList()
        self.relation_4_conv_list = nn.ModuleList()

        self.local_contrast_4_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        self.contrast_fusion_4 = nn.Sequential(
            nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        self.global_4_max_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_4_rest_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_4_pooling_conv = nn.Sequential(
            nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),  # 3→2
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        for _ in range(4):
            self.local_4_conv_list.append(nn.Sequential(
                nn.Conv2d(in_channels, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

            self.rest_4_conv_list.append(nn.Sequential(
                nn.Conv2d(in_channels, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

            self.relation_4_conv_list.append(nn.Sequential(
                nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

        self.local_2_conv_list = nn.ModuleList()
        self.rest_2_conv_list = nn.ModuleList()
        self.relation_2_conv_list = nn.ModuleList()

        self.local_contrast_2_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        self.contrast_fusion_2 = nn.Sequential(
            nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        self.global_2_max_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_2_rest_conv = nn.Sequential(
            nn.Conv2d(in_channels, local_conv_out_channels, 1),
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_2_pooling_conv = nn.Sequential(
            nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),  # 3→2
            nn.BatchNorm2d(local_conv_out_channels),
            nn.ReLU(inplace=True)
        )

        for _ in range(2):
            self.local_2_conv_list.append(nn.Sequential(
                nn.Conv2d(in_channels, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

            self.rest_2_conv_list.append(nn.Sequential(
                nn.Conv2d(in_channels, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

            self.relation_2_conv_list.append(nn.Sequential(
                nn.Conv2d(local_conv_out_channels * 2, local_conv_out_channels, 1),
                nn.BatchNorm2d(local_conv_out_channels),
                nn.ReLU(inplace=True)
            ))

        if use_text_features:
            self.fc_text = nn.Linear(15, local_conv_out_channels)
            self.fc_text_local = nn.Linear(local_conv_out_channels, num_classes) if num_classes > 0 else None
            self.fc_text_rest = nn.Linear(local_conv_out_channels, num_classes) if num_classes > 0 else None
            self.fc_text_local_rest = nn.Linear(local_conv_out_channels, num_classes) if num_classes > 0 else None

            if num_classes > 0:
                init.normal_(self.fc_text.weight, std=0.001)
                init.constant_(self.fc_text.bias, 0)
                init.normal_(self.fc_text_local.weight, std=0.001)
                init.constant_(self.fc_text_local.bias, 0)
                init.normal_(self.fc_text_rest.weight, std=0.001)
                init.constant_(self.fc_text_rest.bias, 0)
                init.normal_(self.fc_text_local_rest.weight, std=0.001)
                init.constant_(self.fc_text_local_rest.bias, 0)

        if num_classes > 0:
            input_dim = local_conv_out_channels

            self.fc_local_6_list = nn.ModuleList()
            self.fc_rest_6_list = nn.ModuleList()
            self.fc_local_rest_6_list = nn.ModuleList()
            for _ in range(num_stripes):
                fc_local = nn.Linear(input_dim, num_classes)
                fc_rest = nn.Linear(input_dim, num_classes)
                fc_local_rest = nn.Linear(input_dim, num_classes)
                init.normal_(fc_local.weight, std=0.001)
                init.constant_(fc_local.bias, 0)
                init.normal_(fc_rest.weight, std=0.001)
                init.constant_(fc_rest.bias, 0)
                init.normal_(fc_local_rest.weight, std=0.001)
                init.constant_(fc_local_rest.bias, 0)
                self.fc_local_6_list.append(fc_local)
                self.fc_rest_6_list.append(fc_rest)
                self.fc_local_rest_6_list.append(fc_local_rest)

            self.fc_local_4_list = nn.ModuleList()
            self.fc_rest_4_list = nn.ModuleList()
            self.fc_local_rest_4_list = nn.ModuleList()
            for _ in range(4):
                fc_local = nn.Linear(input_dim, num_classes)
                fc_rest = nn.Linear(input_dim, num_classes)
                fc_local_rest = nn.Linear(input_dim, num_classes)
                init.normal_(fc_local.weight, std=0.001)
                init.constant_(fc_local.bias, 0)
                init.normal_(fc_rest.weight, std=0.001)
                init.constant_(fc_rest.bias, 0)
                init.normal_(fc_local_rest.weight, std=0.001)
                init.constant_(fc_local_rest.bias, 0)
                self.fc_local_4_list.append(fc_local)
                self.fc_rest_4_list.append(fc_rest)
                self.fc_local_rest_4_list.append(fc_local_rest)

            self.fc_local_2_list = nn.ModuleList()
            self.fc_rest_2_list = nn.ModuleList()
            self.fc_local_rest_2_list = nn.ModuleList()
            for _ in range(2):
                fc_local = nn.Linear(input_dim, num_classes)
                fc_rest = nn.Linear(input_dim, num_classes)
                fc_local_rest = nn.Linear(input_dim, num_classes)
                init.normal_(fc_local.weight, std=0.001)
                init.constant_(fc_local.bias, 0)
                init.normal_(fc_rest.weight, std=0.001)
                init.constant_(fc_rest.bias, 0)
                init.normal_(fc_local_rest.weight, std=0.001)
                init.constant_(fc_local_rest.bias, 0)
                self.fc_local_2_list.append(fc_local)
                self.fc_rest_2_list.append(fc_rest)
                self.fc_local_rest_2_list.append(fc_local_rest)

            self.fc_global_6 = nn.Linear(input_dim, num_classes)
            self.fc_global_max_6 = nn.Linear(local_conv_out_channels, num_classes)
            self.fc_global_rest_6 = nn.Linear(local_conv_out_channels, num_classes)
            self.fc_contrast_fusion_6 = nn.Linear(local_conv_out_channels, num_classes)

            self.fc_global_4 = nn.Linear(input_dim, num_classes)
            self.fc_global_max_4 = nn.Linear(local_conv_out_channels, num_classes)
            self.fc_global_rest_4 = nn.Linear(local_conv_out_channels, num_classes)
            self.fc_contrast_fusion_4 = nn.Linear(local_conv_out_channels, num_classes)

            self.fc_global_2 = nn.Linear(input_dim, num_classes)
            self.fc_global_max_2 = nn.Linear(local_conv_out_channels, num_classes)
            self.fc_global_rest_2 = nn.Linear(local_conv_out_channels, num_classes)
            self.fc_contrast_fusion_2 = nn.Linear(local_conv_out_channels, num_classes)

            init.normal_(self.fc_global_6.weight, std=0.001)
            init.constant_(self.fc_global_6.bias, 0)
            init.normal_(self.fc_global_max_6.weight, std=0.001)
            init.constant_(self.fc_global_max_6.bias, 0)
            init.normal_(self.fc_global_rest_6.weight, std=0.001)
            init.constant_(self.fc_global_rest_6.bias, 0)
            init.normal_(self.fc_contrast_fusion_6.weight, std=0.001)
            init.constant_(self.fc_contrast_fusion_6.bias, 0)

            init.normal_(self.fc_global_4.weight, std=0.001)
            init.constant_(self.fc_global_4.bias, 0)
            init.normal_(self.fc_global_max_4.weight, std=0.001)
            init.constant_(self.fc_global_max_4.bias, 0)
            init.normal_(self.fc_global_rest_4.weight, std=0.001)
            init.constant_(self.fc_global_rest_4.bias, 0)
            init.normal_(self.fc_contrast_fusion_4.weight, std=0.001)
            init.constant_(self.fc_contrast_fusion_4.bias, 0)

            init.normal_(self.fc_global_2.weight, std=0.001)
            init.constant_(self.fc_global_2.bias, 0)
            init.normal_(self.fc_global_max_2.weight, std=0.001)
            init.constant_(self.fc_global_max_2.bias, 0)
            init.normal_(self.fc_global_rest_2.weight, std=0.001)
            init.constant_(self.fc_global_rest_2.bias, 0)
            init.normal_(self.fc_contrast_fusion_2.weight, std=0.001)
            init.constant_(self.fc_contrast_fusion_2.bias, 0)

    def forward(self, x, labels=None, direction='height', text_features=None):

        feat = x
        batch_size = feat.size(0)

        if text_features is not None and text_features.device != feat.device:
            text_features = text_features.to(feat.device)

        if direction == 'height':
            assert (feat.size(2) % self.num_stripes == 0)
            stripe_6 = int(feat.size(2) / self.num_stripes)
            stripe_4 = int(feat.size(2) / 4)
            stripe_2 = int(feat.size(2) / 2)
        else:
            assert (feat.size(3) % self.num_stripes == 0)
            stripe_6 = int(feat.size(3) / self.num_stripes)
            stripe_4 = int(feat.size(3) / 4)
            stripe_2 = int(feat.size(3) / 2)

        local_6_feat_list = []
        local_4_feat_list = []
        local_2_feat_list = []
        rest_6_feat_list = []
        rest_4_feat_list = []
        rest_2_feat_list = []

        stripe_6_raw_list = []
        stripe_4_raw_list = []
        stripe_2_raw_list = []

        final_feat_list = []
        logits_local_rest_list = []
        logits_local_list = []
        logits_rest_list = []
        logits_global_list = []

        text_feat_output = None
        logits_text_local_rest = None
        logits_text_local = None
        logits_text_rest = None

        for i in range(self.num_stripes):
            if direction == 'height':
                stripe_raw = feat[:, :, i * stripe_6: (i + 1) * stripe_6, :]
                stripe_6_raw_list.append(stripe_raw)

                local_6_feat = F.max_pool2d(
                    stripe_raw,
                    (stripe_6, feat.size(-1)))
            else:
                stripe_raw = feat[:, :, :, i * stripe_6: (i + 1) * stripe_6]
                stripe_6_raw_list.append(stripe_raw)

                local_6_feat = F.max_pool2d(
                    stripe_raw,
                    (feat.size(2), stripe_6))
            local_6_feat_list.append(local_6_feat)

        local_contrast_6_list = []
        for i in range(self.num_stripes):
            stripe_raw = stripe_6_raw_list[i]
            if direction == 'height':
                stripe_avg = F.avg_pool2d(stripe_raw, (stripe_6, feat.size(-1)))
            else:
                stripe_avg = F.avg_pool2d(stripe_raw, (feat.size(2), stripe_6))
            local_contrast = local_6_feat_list[i] - stripe_avg
            local_contrast_6_list.append(local_contrast)

        if local_contrast_6_list:
            local_contrast_6_global = sum(local_contrast_6_list) / len(local_contrast_6_list)
        else:
            local_contrast_6_global = torch.zeros_like(local_6_feat_list[0])

        global_6_max_feat = F.max_pool2d(feat, (feat.size(2), feat.size(3)))
        global_6_rest_feat = (sum(local_6_feat_list) - global_6_max_feat) / (self.num_stripes - 1)

        global_6_max_feat_conv = self.global_6_max_conv(global_6_max_feat)
        global_6_rest_feat_conv = self.global_6_rest_conv(global_6_rest_feat)
        local_contrast_6_conv = self.local_contrast_6_conv(local_contrast_6_global)

        contrast_features_6 = torch.cat((global_6_rest_feat_conv, local_contrast_6_conv), 1)
        fused_contrast_6 = self.contrast_fusion_6(contrast_features_6)

        global_features_6 = torch.cat((global_6_max_feat_conv, fused_contrast_6), 1)
        global_fused_6 = self.global_6_pooling_conv(global_features_6)

        global_6_feat = (global_6_max_feat_conv + global_fused_6).squeeze(3).squeeze(2)

        for i in range(self.num_stripes):
            rest_indices = [j for j in range(self.num_stripes) if j != i]
            rest_feat = sum([local_6_feat_list[j] for j in rest_indices]) / len(rest_indices)
            rest_6_feat_list.append(rest_feat)

        for i in range(4):
            if direction == 'height':
                stripe_raw = feat[:, :, i * stripe_4: (i + 1) * stripe_4, :]
                stripe_4_raw_list.append(stripe_raw)
                local_4_feat = F.max_pool2d(
                    stripe_raw,
                    (stripe_4, feat.size(-1)))
            else:
                stripe_raw = feat[:, :, :, i * stripe_4: (i + 1) * stripe_4]
                stripe_4_raw_list.append(stripe_raw)
                local_4_feat = F.max_pool2d(
                    stripe_raw,
                    (feat.size(2), stripe_4))
            local_4_feat_list.append(local_4_feat)

        local_contrast_4_list = []
        for i in range(4):
            stripe_raw = stripe_4_raw_list[i]
            if direction == 'height':
                stripe_avg = F.avg_pool2d(stripe_raw, (stripe_4, feat.size(-1)))
            else:
                stripe_avg = F.avg_pool2d(stripe_raw, (feat.size(2), stripe_4))
            local_contrast = local_4_feat_list[i] - stripe_avg
            local_contrast_4_list.append(local_contrast)

        local_contrast_4_global = sum(local_contrast_4_list) / len(
            local_contrast_4_list) if local_contrast_4_list else torch.zeros_like(local_4_feat_list[0])

        global_4_max_feat = F.max_pool2d(feat, (feat.size(2), feat.size(3)))
        global_4_rest_feat = (sum(local_4_feat_list) - global_4_max_feat) / 3

        global_4_max_feat_conv = self.global_4_max_conv(global_4_max_feat)
        global_4_rest_feat_conv = self.global_4_rest_conv(global_4_rest_feat)
        local_contrast_4_conv = self.local_contrast_4_conv(local_contrast_4_global)

        contrast_features_4 = torch.cat((global_4_rest_feat_conv, local_contrast_4_conv), 1)
        fused_contrast_4 = self.contrast_fusion_4(contrast_features_4)

        global_features_4 = torch.cat((global_4_max_feat_conv, fused_contrast_4), 1)
        global_fused_4 = self.global_4_pooling_conv(global_features_4)

        global_4_feat = (global_4_max_feat_conv + global_fused_4).squeeze(3).squeeze(2)

        for i in range(4):
            rest_indices = [j for j in range(4) if j != i]
            rest_feat = sum([local_4_feat_list[j] for j in rest_indices]) / len(rest_indices)
            rest_4_feat_list.append(rest_feat)

        for i in range(2):
            if direction == 'height':
                stripe_raw = feat[:, :, i * stripe_2: (i + 1) * stripe_2, :]
                stripe_2_raw_list.append(stripe_raw)
                local_2_feat = F.max_pool2d(
                    stripe_raw,
                    (stripe_2, feat.size(-1)))
            else:
                stripe_raw = feat[:, :, :, i * stripe_2: (i + 1) * stripe_2]
                stripe_2_raw_list.append(stripe_raw)
                local_2_feat = F.max_pool2d(
                    stripe_raw,
                    (feat.size(2), stripe_2))
            local_2_feat_list.append(local_2_feat)

        local_contrast_2_list = []
        for i in range(2):
            stripe_raw = stripe_2_raw_list[i]
            if direction == 'height':
                stripe_avg = F.avg_pool2d(stripe_raw, (stripe_2, feat.size(-1)))
            else:
                stripe_avg = F.avg_pool2d(stripe_raw, (feat.size(2), stripe_2))
            local_contrast = local_2_feat_list[i] - stripe_avg
            local_contrast_2_list.append(local_contrast)

        local_contrast_2_global = sum(local_contrast_2_list) / len(
            local_contrast_2_list) if local_contrast_2_list else torch.zeros_like(local_2_feat_list[0])

        global_2_max_feat = F.max_pool2d(feat, (feat.size(2), feat.size(3)))
        global_2_rest_feat = (sum(local_2_feat_list) - global_2_max_feat)

        global_2_max_feat_conv = self.global_2_max_conv(global_2_max_feat)
        global_2_rest_feat_conv = self.global_2_rest_conv(global_2_rest_feat)
        local_contrast_2_conv = self.local_contrast_2_conv(local_contrast_2_global)

        contrast_features_2 = torch.cat((global_2_rest_feat_conv, local_contrast_2_conv), 1)
        fused_contrast_2 = self.contrast_fusion_2(contrast_features_2)

        global_features_2 = torch.cat((global_2_max_feat_conv, fused_contrast_2), 1)
        global_fused_2 = self.global_2_pooling_conv(global_features_2)

        global_2_feat = (global_2_max_feat_conv + global_fused_2).squeeze(3).squeeze(2)

        for i in range(2):
            rest_indices = [j for j in range(2) if j != i]
            rest_feat = sum([local_2_feat_list[j] for j in rest_indices]) / len(rest_indices)
            rest_2_feat_list.append(rest_feat)

        if self.use_text_features and text_features is not None:
            text_feat = self.fc_text(text_features)
            text_feat_output = text_feat

            if self.num_classes > 0 and labels is not None:
                logits_text_local = self.fc_text_local(text_feat)
                logits_text_rest = self.fc_text_rest(text_feat)
                logits_text_local_rest = self.fc_text_local_rest(text_feat)


        for i in range(self.num_stripes):
            local_6_feat_visual = self.local_6_conv_list[i](local_6_feat_list[i]).squeeze(3).squeeze(2)
            input_rest_6_feat_visual = self.rest_6_conv_list[i](rest_6_feat_list[i]).squeeze(3).squeeze(2)

            input_local_rest_6_feat = torch.cat((local_6_feat_visual, input_rest_6_feat_visual), 1).unsqueeze(
                2).unsqueeze(3)
            local_rest_6_feat_visual = self.relation_6_conv_list[i](input_local_rest_6_feat)
            local_rest_6_feat_visual = (
                        local_rest_6_feat_visual + local_6_feat_visual.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)

            local_6_feat = local_6_feat_visual
            input_rest_6_feat = input_rest_6_feat_visual
            local_rest_6_feat = local_rest_6_feat_visual

            final_feat_list.append(local_rest_6_feat)

            if self.num_classes > 0 and labels is not None:
                logits_local_rest_list.append(self.fc_local_rest_6_list[i](local_rest_6_feat))
                logits_local_list.append(self.fc_local_6_list[i](local_6_feat))
                logits_rest_list.append(self.fc_rest_6_list[i](input_rest_6_feat))


        for i in range(4):
            local_4_feat_visual = self.local_4_conv_list[i](local_4_feat_list[i]).squeeze(3).squeeze(2)
            input_rest_4_feat_visual = self.rest_4_conv_list[i](rest_4_feat_list[i]).squeeze(3).squeeze(2)

            input_local_rest_4_feat = torch.cat((local_4_feat_visual, input_rest_4_feat_visual), 1).unsqueeze(
                2).unsqueeze(3)
            local_rest_4_feat_visual = self.relation_4_conv_list[i](input_local_rest_4_feat)
            local_rest_4_feat_visual = (
                        local_rest_4_feat_visual + local_4_feat_visual.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)

            local_4_feat = local_4_feat_visual
            input_rest_4_feat = input_rest_4_feat_visual
            local_rest_4_feat = local_rest_4_feat_visual

            final_feat_list.append(local_rest_4_feat)

            if self.num_classes > 0 and labels is not None:
                logits_local_rest_list.append(self.fc_local_rest_4_list[i](local_rest_4_feat))
                logits_local_list.append(self.fc_local_4_list[i](local_4_feat))
                logits_rest_list.append(self.fc_rest_4_list[i](input_rest_4_feat))

        for i in range(2):
            local_2_feat_visual = self.local_2_conv_list[i](local_2_feat_list[i]).squeeze(3).squeeze(2)
            input_rest_2_feat_visual = self.rest_2_conv_list[i](rest_2_feat_list[i]).squeeze(3).squeeze(2)

            input_local_rest_2_feat = torch.cat((local_2_feat_visual, input_rest_2_feat_visual), 1).unsqueeze(
                2).unsqueeze(3)
            local_rest_2_feat_visual = self.relation_2_conv_list[i](input_local_rest_2_feat)
            local_rest_2_feat_visual = (
                        local_rest_2_feat_visual + local_2_feat_visual.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)

            local_2_feat = local_2_feat_visual
            input_rest_2_feat = input_rest_2_feat_visual
            local_rest_2_feat = local_rest_2_feat_visual

            final_feat_list.append(local_rest_2_feat)

            if self.num_classes > 0 and labels is not None:
                logits_local_rest_list.append(self.fc_local_rest_2_list[i](local_rest_2_feat))
                logits_local_list.append(self.fc_local_2_list[i](local_2_feat))
                logits_rest_list.append(self.fc_rest_2_list[i](input_rest_2_feat))

        final_feat_list.append(global_6_feat)
        final_feat_list.append(global_4_feat)
        final_feat_list.append(global_2_feat)

        if text_feat_output is not None:
            final_feat_list.append(text_feat_output)

        if self.num_classes > 0 and labels is not None:
            logits_global_list.append(self.fc_global_6(global_6_feat))
            logits_global_list.append(self.fc_global_max_6(global_6_max_feat_conv.squeeze(3).squeeze(2)))
            logits_global_list.append(self.fc_global_rest_6(global_6_rest_feat_conv.squeeze(3).squeeze(2)))
            logits_global_list.append(self.fc_contrast_fusion_6(fused_contrast_6.squeeze(3).squeeze(2)))

            logits_global_list.append(self.fc_global_4(global_4_feat))
            logits_global_list.append(self.fc_global_max_4(global_4_max_feat_conv.squeeze(3).squeeze(2)))
            logits_global_list.append(self.fc_global_rest_4(global_4_rest_feat_conv.squeeze(3).squeeze(2)))
            logits_global_list.append(self.fc_contrast_fusion_4(fused_contrast_4.squeeze(3).squeeze(2)))

            logits_global_list.append(self.fc_global_2(global_2_feat))
            logits_global_list.append(self.fc_global_max_2(global_2_max_feat_conv.squeeze(3).squeeze(2)))
            logits_global_list.append(self.fc_global_rest_2(global_2_rest_feat_conv.squeeze(3).squeeze(2)))
            logits_global_list.append(self.fc_contrast_fusion_2(fused_contrast_2.squeeze(3).squeeze(2)))

            if logits_text_local_rest is not None:
                logits_local_rest_list.append(logits_text_local_rest)
                logits_local_list.append(logits_text_local)
                logits_rest_list.append(logits_text_rest)

        if labels is not None:
            outputs = (
                final_feat_list,
                logits_local_rest_list,
                logits_local_list,
                logits_rest_list,
                logits_global_list
            )

            if text_feat_output is not None:
                text_outputs = (
                    text_feat_output,
                    logits_text_local_rest if logits_text_local_rest is not None else None,
                    logits_text_local if logits_text_local is not None else None,
                    logits_text_rest if logits_text_rest is not None else None
                )
                return outputs, text_outputs
            else:
                return outputs
        else:
            return final_feat_list