"""Hand-Object Relation (HOR) Module.

Contains the two branches described in the paper:
  - Spatial Weighting: generates spatial attention maps for hand-object union
    features and produces the spatial attention score S_s.
  - Cross-Region Attention: models contextual dependencies between hand and
    object-union features and produces the cross-region interaction score S_c.
"""

import torch
from torch import nn
import torch.nn.functional as F


class SpatialWeighting(nn.Module):
    """Spatial Weighting branch of the HOR module.

    Generates L attention maps over hand-object union features to highlight
    key interaction areas, then projects them to 4-class contact scores.
    """

    def __init__(self, in_channels, num_attention_maps):
        super(SpatialWeighting, self).__init__()
        self.in_channels = in_channels
        self.num_attention_maps = num_attention_maps
        self.W = nn.Conv2d(in_channels, num_attention_maps,
                           kernel_size=1, padding=0, bias=False)
        self.phi = nn.Conv2d(in_channels, self.num_attention_maps * 4,
                             kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        B, C, H, W = x.size()

        spatial_attention_maps = F.softmax(
            self.W(x).view(B, self.num_attention_maps, H * W), dim=2
        ).unsqueeze(2)  # [B, L, 1, HW]

        contact_scores = self.phi(x).view(B, self.num_attention_maps, 4, H * W)  # [B, L, 4, HW]
        contact_scores = torch.sum(
            spatial_attention_maps * contact_scores, dim=3, keepdim=False
        )  # [B, L, 4]

        contact_scores = torch.mean(contact_scores, dim=1, keepdim=False)  # [B, 4]

        return contact_scores


class CrossRegionAttention(nn.Module):
    """Cross-Region Attention branch of the HOR module.

    Computes pairwise affinities between hand features and hand-object union
    features to produce enhanced hand representations that encode contextual
    dependencies across regions.
    """

    def __init__(self, in_channels):
        super(CrossRegionAttention, self).__init__()
        self.W_H = nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0)
        self.W_U = nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0)

        self.bn_layer = nn.GroupNorm(32, in_channels)
        nn.init.constant_(self.bn_layer.weight, 0)
        nn.init.constant_(self.bn_layer.bias, 0)
        nn.init.kaiming_normal_(self.W_H.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.W_U.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, Hand, U):
        B, C, H, W = Hand.size()

        A = torch.matmul(
            self.W_H(Hand).view(B, C, H * W).permute(0, 2, 1),
            self.W_U(U).view(B, C, H * W)
        )  # [B, HW, HW]

        A = F.softmax(A, dim=-1)
        U = U.view(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]

        out = torch.matmul(A, U).permute(0, 2, 1).contiguous().view(B, C, H, W)  # [B, C, H, W]
        out = self.bn_layer(out) + Hand

        return out
