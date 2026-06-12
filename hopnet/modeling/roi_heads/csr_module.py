"""Contrastive Spatial Refinement (CSR) Module.

Contains the components described in the paper:
  - CGE (Contrastive Geometric Embedding): enhances hand feature
    discriminability by anchoring at geometric centres and applying a
    contrastive loss.
  - RSL (Relative Spatial Localization): refines body/person features
    using relative spatial coordinates between hands and persons.
  - BE  (Bidirectional Enhancement): symmetrically refines hand features
    conditioned on the already-refined person features (the reverse
    direction of RSL).
"""

import torch
from torch import nn
import torch.nn.functional as F
from collections import defaultdict
import fvcore.nn.weight_init as weight_init


# ---------------------------------------------------------------------------
#  Contrastive loss (no learnable parameters)
# ---------------------------------------------------------------------------

class _ContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temp = temperature

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n = features.size(0)
        features_norm = F.normalize(features, dim=1)
        logits = features_norm.mm(features_norm.t()) / self.temp
        targets = torch.arange(n, dtype=torch.long, device=features.device)
        return F.cross_entropy(logits, targets, reduction="sum")


# ---------------------------------------------------------------------------
#  CGE  –  Contrastive Geometric Embedding
# ---------------------------------------------------------------------------

class ContrastiveGeometricEmbedding(nn.Module):
    """Contrastive Geometric Embedding (CGE) of the CSR module.

    Samples hand-centre features from a fused feature map and applies a
    contrastive loss so that different hand identities are separated in the
    embedding space.
    """

    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.contrastive_loss = _ContrastiveLoss()

    def forward(self, features, hand_boxes):
        if self.training:
            if len(hand_boxes) == 0:
                return torch.tensor(0).to(self.device), None
            centers = hand_boxes.get_centers()
            instance = defaultdict(list)
            instance["hand_centers"] = centers
            centers = centers / 4

            contrastive_loss = 0.0
            total_instances = 0
            for i in range(features.size(0)):
                instance_coord = centers.to(self.device)
                instance_param = self._sample_feats(features[i], instance_coord)
                contrastive_loss += self.contrastive_loss(instance_param)
                total_instances += instance_coord.size(0)
                instance["hand_center_features"] = instance_param

            return contrastive_loss / total_instances, instance
        else:
            if len(hand_boxes) == 0:
                return None
            centers = hand_boxes.get_centers()
            instance = defaultdict(list)
            instance["hand_centers"] = centers
            centers = centers / 4
            for i in range(features.size(0)):
                instance_coord = centers.to(self.device)
                instance_param = self._sample_feats(features[i], instance_coord)
                instance["hand_center_features"] = instance_param
            return instance

    def _sample_feats(self, features, pos_ind):
        pos_ind_long = pos_ind.long()
        feats = features[:, pos_ind_long[:, 1], pos_ind_long[:, 0]]
        return feats.permute(1, 0)



# ---------------------------------------------------------------------------
#  Channel / Spatial attention helpers (used by RSL and BE)
# ---------------------------------------------------------------------------

class _ChannelAtten(nn.Module):
    """Channel attention conditioned on an instance parameter vector."""

    def __init__(self, in_channels, out_channels):
        super(_ChannelAtten, self).__init__()
        self.atn = nn.Linear(in_channels, out_channels)

    def forward(self, global_features, instance_params):
        B, C, H, W = global_features.size()
        instance_params = self.atn(instance_params).reshape(B, C, 1, 1)
        return global_features * instance_params.expand_as(global_features)


class _SpatialAtten(nn.Module):
    """Spatial attention conditioned on an instance parameter vector and
    relative coordinate offsets."""

    def __init__(self, in_channels, out_channels, coord_normalise=True):
        super(_SpatialAtten, self).__init__()
        self.atn = nn.Linear(in_channels, out_channels)
        self.conv = nn.Conv2d(3, 1, 5, 1, 2)
        self.coord_normalise = coord_normalise

    def forward(self, global_features, instance_params, instance_inds):
        B, C, H, W = global_features.size()
        instance_params = self.atn(instance_params).reshape(B, C, 1, 1)
        feats = global_features * instance_params.expand_as(global_features)
        fsum = torch.sum(feats, dim=1, keepdim=True)
        locations = _compute_locations(H, W, stride=1, device=global_features.device)
        instance_locations = torch.flip(instance_inds, [1])
        n_inst = instance_inds.size(0)
        relative_coords = instance_locations.reshape(-1, 1, 2) - locations.reshape(1, -1, 2)
        relative_coords = relative_coords.permute(0, 2, 1).float()
        if self.coord_normalise:
            relative_coords = relative_coords / 1.75
        relative_coords = relative_coords.to(dtype=global_features.dtype)
        relative_coords = relative_coords.reshape(n_inst, 2, H, W)
        input_feats = torch.cat((fsum, relative_coords), dim=1)
        mask = self.conv(input_feats).sigmoid()
        return global_features * mask


def _compute_locations(h, w, stride, device):
    shifts_x = torch.arange(0, w * stride, step=stride, dtype=torch.float32, device=device)
    shifts_y = torch.arange(0, h * stride, step=stride, dtype=torch.float32, device=device)
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
    shift_x = shift_x.reshape(-1)
    shift_y = shift_y.reshape(-1)
    locations = torch.stack((shift_x, shift_y), dim=1) + stride // 2
    return locations


# ---------------------------------------------------------------------------
#  RSL  –  Relative Spatial Localization  (body-side refinement)
# ---------------------------------------------------------------------------

class RelativeSpatialLocalization(nn.Module):
    """Relative Spatial Localization (RSL) of the CSR module.

    Refines body/person features conditioned on hand-centre features and
    their relative spatial positions.  Produces a per-person feature vector
    that captures hand-person proximity.
    """

    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.in_channels = 256
        self.in_hand_channels = 1024
        self.channels = 256
        self.prior_prob = 0.01

        self.conv_down = nn.Conv2d(self.in_channels, self.channels, 1, 1, 0)
        self.c_attn = _ChannelAtten(self.in_hand_channels, self.channels)
        self.s_attn = _SpatialAtten(self.in_hand_channels, self.channels, coord_normalise=False)
        self.fuse_attn = nn.Conv2d(self.channels * 2, self.channels, 1, 1, 0)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                weight_init.c2_xavier_fill(m)

    def forward(self, body_features, instances):
        if body_features is None or body_features.numel() == 0:
            return []

        body_features = self.conv_down(body_features)
        instances = self._compute_relative_coords(instances)

        body_feature_list = []
        for i in range(body_features.size(0)):
            instance_features = body_features[i:i+1].repeat(
                instances['hand_center_features'].shape[0], 1, 1, 1)
            instance_params = instances['hand_center_features']

            c_instance_feats = self.c_attn(instance_features, instance_params)
            s_instance_feats = self.s_attn(
                instance_features, instance_params,
                instances['body_relative_instance_coord'][i])

            cond_instance_feats = torch.cat((c_instance_feats, s_instance_feats), dim=1)
            cond_instance_feats = self.fuse_attn(cond_instance_feats)
            cond_instance_feats = F.relu(cond_instance_feats)

            cond_instance_feats = torch.sum(cond_instance_feats, dim=0).unsqueeze(0)
            cond_instance_feats = F.normalize(cond_instance_feats, dim=1)
            cond_instance_feats = F.adaptive_max_pool2d(cond_instance_feats, (1, 1)).view(1, -1)
            body_feature_list.append(cond_instance_feats)

        body_features = torch.cat(body_feature_list, dim=0)
        return body_features

    def _compute_relative_coords(self, instances):
        body_centers = instances['body_centers']
        hand_centers = instances['gt_hand_centers']

        scaled_coords = []
        for body_center in body_centers:
            relative_coords_for_body = body_center - hand_centers
            distances = torch.norm(relative_coords_for_body, dim=1, keepdim=True)
            scale_factor = 3.0 / torch.max(distances)
            scaled_relative_coords = (relative_coords_for_body * scale_factor).long() + 3
            scaled_relative_coords[:, 1] = -scaled_relative_coords[:, 1] + 6
            scaled_coords.append(scaled_relative_coords.clamp(0, 6))

        if scaled_coords:
            scaled_coords = torch.stack(scaled_coords)

        instances['body_relative_instance_coord'] = scaled_coords
        return instances


# ---------------------------------------------------------------------------
#  BE  –  Bidirectional Enhancement  (hand-side refinement)
# ---------------------------------------------------------------------------

class BidirectionalEnhancement(nn.Module):
    """Bidirectional Enhancement (BE) of the CSR module.

    Refines hand features conditioned on body-centre features and their
    relative spatial positions.  This is the reverse direction of RSL,
    producing interaction-aware hand features.
    """

    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.in_channels = 256
        self.in_body_channels = 256
        self.channels = 64
        self.prior_prob = 0.01

        self.conv_down = nn.Conv2d(self.in_channels, self.channels, 1, 1, 0)
        self.c_attn = _ChannelAtten(self.in_body_channels, self.channels)
        self.s_attn = _SpatialAtten(self.in_body_channels, self.channels, coord_normalise=True)
        self.fuse_attn = nn.Conv2d(self.channels * 2, self.channels, 1, 1, 0)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                weight_init.c2_xavier_fill(m)

    def forward(self, hand_features, instances):
        if hand_features is None or hand_features.numel() == 0:
            return []

        hand_features = self.conv_down(hand_features)
        instances = self._compute_relative_coords(instances)

        hand_feature_list = []
        for i in range(hand_features.size(0)):
            instance_features = hand_features[i:i+1].repeat(
                instances['body_center_features'].shape[0], 1, 1, 1)
            instance_params = instances['body_center_features']

            c_instance_feats = self.c_attn(instance_features, instance_params)
            s_instance_feats = self.s_attn(
                instance_features, instance_params,
                instances['relative_instance_coord'][i])

            cond_instance_feats = torch.cat((c_instance_feats, s_instance_feats), dim=1)
            cond_instance_feats = self.fuse_attn(cond_instance_feats)
            cond_instance_feats = F.relu(cond_instance_feats)
            hand_feature_list.append(cond_instance_feats)

        return hand_feature_list

    def _compute_relative_coords(self, instances):
        body_centers = instances['body_centers']
        hand_centers = instances['hand_centers']

        relative_coords = []
        for hand_center in hand_centers:
            relative_coords_for_hand = hand_center - body_centers
            distances = torch.norm(relative_coords_for_hand, dim=1, keepdim=True)
            scale_factor = 3.0 / torch.max(distances)
            scaled_relative_coords = (relative_coords_for_hand * scale_factor).long() + 3
            relative_coords.append(scaled_relative_coords.clamp(0, 6))

        if relative_coords:
            relative_coords = torch.stack(relative_coords)

        instances['relative_instance_coord'] = relative_coords
        return instances

