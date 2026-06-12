import torch
from torch import nn
from torch.nn import functional as F
from detectron2.layers import ShapeSpec, cat
from detectron2.utils.registry import Registry
import numpy as np
import fvcore.nn.weight_init as weight_init
from .hor_module import CrossRegionAttention, SpatialWeighting
from .csr_module import BidirectionalEnhancement

ROI_CONTACT_HEAD_REGISTRY = Registry("ROI_CONTACT_HEAD")

def contact_loss(pred_raw_scores, instances, pos_weight, device):
    """
    Compute the binary cross-entropy loss (Multi-label class loss)
    """
    gt_cats = []
    for instances_per_image in instances:
        if len(instances_per_image) == 0:
            continue
        gt_cats.append(instances_per_image.gt_cats)

    if len(gt_cats) == 0:
        return pred_raw_scores.sum() * 0

    gt_cats = cat(gt_cats, dim=0)

    # Do not consider categories marked "unsure (marked by 2)"
    row_mask = (gt_cats < 2).sum(dim=1) == 4
    gt_cats = gt_cats[row_mask, :]
    pred_raw_scores = pred_raw_scores[row_mask, :]

    if not gt_cats.shape[0]:
        return pred_raw_scores.sum() * 0

    if pos_weight:
        pos_weight = torch.FloatTensor(pos_weight).to(device)
    else:
        pos_weight = None

    contact_loss = F.binary_cross_entropy_with_logits(pred_raw_scores, gt_cats, pos_weight=pos_weight)
    return contact_loss

def contact_head_inference(pred_raw_scores, pred_instances):
    """
    Convert the raw scores of the contact head to sigmoid scores and add new
    "pred_cats" field to pred_instances.
    """
    pred_cats = pred_raw_scores.sigmoid()
    num_boxes_per_image = [len(i) for i in pred_instances]
    pred_cats = pred_cats.split(num_boxes_per_image, dim=0)

    for cats, instances in zip(pred_cats, pred_instances):
        instances.pred_cats = cats

@ROI_CONTACT_HEAD_REGISTRY.register()
class ContactHead(nn.Module):
    """
    Contact prediction head that integrates the HOR module (Spatial Weighting
    and Cross-Region Attention) and the CSR module (Bidirectional Enhancement)
    to predict 4-class hand contact states.
    """
    def __init__(self, cfg, input_shape: ShapeSpec):

        super(ContactHead, self).__init__()

        hand_fcs = cfg.MODEL.ROI_CONTACT_HEAD.HAND_FCS
        hand_object_fcs = cfg.MODEL.ROI_CONTACT_HEAD.HAND_OBJECT_FCS
        hand_body_fcs = cfg.MODEL.ROI_CONTACT_HEAD.HAND_BODY_FCS
        cross_attention_fcs = cfg.MODEL.ROI_CONTACT_HEAD.CROSS_ATTENTION_FCS
        project_dims = cfg.MODEL.ROI_CONTACT_HEAD.PROJECT_DIMS
        num_spatial_attns = cfg.MODEL.ROI_CONTACT_HEAD.NUM_SPATIAL_ATTENTION
        self.pos_weight = cfg.MODEL.ROI_CONTACT_HEAD.POS_WEIGHT
        self.device = cfg.MODEL.DEVICE

        assert len(hand_fcs) > 0

        # CSR: Bidirectional Enhancement (BE) – hand-side refinement
        self.csr_hand_refiner = BidirectionalEnhancement(cfg)

        # CSR path: MLP for person-context score S_p
        self.hand_body_fcs = []
        self._output_size = (input_shape.channels // 4, input_shape.height, input_shape.width)
        for k, fc_dim in enumerate(hand_body_fcs):
            fc = nn.Linear(np.prod(self._output_size), fc_dim)
            self.add_module("fc_hand_body_{}".format(k + 1), fc)
            self.hand_body_fcs.append(fc)
            self._output_size = fc_dim
        for layer in self.hand_body_fcs:
            weight_init.c2_xavier_fill(layer)

        # HOR path: MLP for hand features
        self._output_size = (input_shape.channels, input_shape.height, input_shape.width)
        self.hand_fcs = []
        for k, fc_dim in enumerate(hand_fcs):
            fc = nn.Linear(np.prod(self._output_size), fc_dim)
            self.add_module("fc_hand_{}".format(k + 1), fc)
            self.hand_fcs.append(fc)
            self._output_size = fc_dim
        for layer in self.hand_fcs:
            weight_init.c2_xavier_fill(layer)

        # HOR path: MLP for union (hand-object) features
        self._output_size = (input_shape.channels, input_shape.height, input_shape.width)
        self.hand_object_fcs = []
        for k, fc_dim in enumerate(hand_object_fcs):
            fc = nn.Linear(np.prod(self._output_size), fc_dim)
            self.add_module("fc_hand_object_{}".format(k + 1), fc)
            self.hand_object_fcs.append(fc)
            self._output_size = fc_dim
        for layer in self.hand_object_fcs:
            weight_init.c2_xavier_fill(layer)

        # HOR: Cross-Region Attention
        self.cross_attention = CrossRegionAttention(input_shape.channels)
        self._output_size = (input_shape.channels, input_shape.height, input_shape.width)
        self.cross_attention_fcs = []
        for k, fc_dim in enumerate(cross_attention_fcs):
            fc = nn.Linear(np.prod(self._output_size), fc_dim)
            self.add_module("cross_attention_fc{}".format(k + 1), fc)
            self.cross_attention_fcs.append(fc)
            self._output_size = fc_dim
        for layer in self.cross_attention_fcs:
            weight_init.c2_xavier_fill(layer)

        # HOR: Spatial Weighting
        self.spatial_attention = SpatialWeighting(input_shape.channels, num_spatial_attns)

        # Fusion MLP (combines H_f, C_f, U_f)
        self.project_fcs = []
        for k, fc_dim in enumerate(project_dims):
            if k==0:
                fc = nn.Linear(np.prod(self._output_size*3), fc_dim)
            else:
                fc = nn.Linear(np.prod(self._output_size), fc_dim)
            self.add_module("project_fc{}".format(k + 1), fc)
            self.project_fcs.append(fc)
            self._output_size = fc_dim

        for layer in self.project_fcs:
            weight_init.c2_xavier_fill(layer)

        # Final contact state classifier
        self.classifier =nn. Linear(self._output_size, 4)
        weight_init.c2_xavier_fill(self.classifier)

    def forward(self, hand_features, hand_object_features, instances, csr_context):
        """
        Returns:
            A dict of losses in training. The predicted "instances" in inference.
        """
        # ------------------------------------------------------------------
        #  CSR path  →  person-context score S_p
        # ------------------------------------------------------------------
        S_p_scores = []
        if csr_context is not None:
            if self.training:
                hand_centers = instances[0].proposal_boxes.get_centers()
            else:
                hand_centers = instances[0].pred_boxes.get_centers()
            csr_context['hand_centers'] = hand_centers
            if csr_context['body_center_features'] != []:
                # BE: bidirectional hand-side refinement
                hand_feature_list = self.csr_hand_refiner(hand_features, csr_context)
                if hand_feature_list != []:
                    for hand_feature in hand_feature_list:
                        hand_feature = torch.flatten(hand_feature, start_dim=1)
                        for layer in self.hand_body_fcs[:-1]:
                            hand_feature = F.relu(layer(hand_feature))
                        scores = self.hand_body_fcs[-1](hand_feature)
                        scores = torch.max(scores, dim=0).values.unsqueeze(0)
                        S_p_scores.append(scores)

        # ------------------------------------------------------------------
        #  HOR path  →  cross-region interaction score S_c
        # ------------------------------------------------------------------
        cross_attn_features = []
        num_hands = hand_features.shape[0]
        for i in range(num_hands):
            if hand_object_features[i].shape[0]:
                hand_ftr = hand_features[i:i+1].repeat(hand_object_features[i].shape[0], 1, 1, 1)
                hand_obj_ftr = hand_object_features[i]
                cross_attn_ftrs = self.cross_attention(hand_ftr, hand_obj_ftr)
                cross_attn_features.append(cross_attn_ftrs)
            else:
                hand_ftr = hand_features[i:i+1]
                cross_attn_features.append(hand_ftr)

        cross_attn_projected = []
        for feature in cross_attn_features:
            feature = torch.flatten(feature, start_dim=1) #[M_i, -1]
            for layer in self.cross_attention_fcs:
                feature = F.relu(layer(feature))
            cross_attn_projected.append(feature)

        hand_features = torch.flatten(hand_features, start_dim=1)
        for layer in self.hand_fcs:
            hand_features = F.relu(layer(hand_features))

        # ------------------------------------------------------------------
        #  HOR path  →  spatial weighting score S_s
        # ------------------------------------------------------------------
        S_s_scores = []
        for feature in hand_object_features:
            scores = self.spatial_attention(feature) #[M_i, 4]
            S_s_scores.append(scores)

        union_projected = []
        for feature in hand_object_features:
            feature = torch.flatten(feature, start_dim=1)
            for layer in self.hand_object_fcs:
                feature = F.relu(layer(feature))
            union_projected.append(feature)

        # ------------------------------------------------------------------
        #  Fusion: S = S_s + Classifier(Concat(H_f, C_f, U_f)) + S_p
        # ------------------------------------------------------------------
        num_hands = hand_features.shape[0]
        final_scores = []
        for i in range(num_hands):
            if hand_object_features[i].shape[0]:
                hand_ftr = hand_features[i:i+1].repeat(hand_object_features[i].shape[0], 1)
                projected_features = torch.cat(
                    [
                        hand_ftr, cross_attn_projected[i], union_projected[i]
                    ], dim=1
                )
                for layer in self.project_fcs:
                    projected_features = layer(projected_features)

                scores = self.classifier(projected_features)
                scores = scores + S_s_scores[i]

                scores = torch.max(scores, dim=0).values.unsqueeze(0)
                if S_p_scores != []:
                    scores = scores + S_p_scores[i]

                final_scores.append(scores)
            else:
                projected_features = torch.cat([hand_features[i:i+1] for j in range(3)], dim=1)
                for layer in self.project_fcs:
                    projected_features = layer(projected_features)
                scores = self.classifier(projected_features)
                final_scores.append(scores)


        if num_hands:
            out = torch.cat(final_scores, dim=0)
        else:
            out = hand_features.view(0, 4)

        if self.training:
            return {"loss_contact": contact_loss(out, instances, self.pos_weight, self.device)}
        else:
            contact_head_inference(out, instances)
            return instances

def build_contact_head(cfg, input_shape):
    """Build a contact head defined by `cfg.MODEL.ROI_CONTACT_HEAD.NAME`."""
    name = cfg.MODEL.ROI_CONTACT_HEAD.NAME
    return ROI_CONTACT_HEAD_REGISTRY.get(name)(cfg, input_shape)
