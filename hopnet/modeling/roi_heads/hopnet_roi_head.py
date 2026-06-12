from typing import Dict, List, Optional, Tuple, Union
import torch

from detectron2.layers import ShapeSpec
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.modeling.roi_heads import select_foreground_proposals
from .contact_head import build_contact_head
from detectron2.modeling.poolers import ROIPooler
from detectron2.modeling.roi_heads.box_head import build_box_head
from detectron2.modeling.roi_heads.fast_rcnn import FastRCNNOutputLayers, FastRCNNOutputs
from detectron2.modeling.roi_heads.mask_head import build_mask_head
from detectron2.modeling import ROI_HEADS_REGISTRY, StandardROIHeads
from hopnet.utils.extend_utils_boxes import get_union_box

import torch.nn.functional as F
from .csr_module import ContrastiveGeometricEmbedding, RelativeSpatialLocalization

@ROI_HEADS_REGISTRY.register()
class HOPNetROIHeads(StandardROIHeads):
    """
    HOPNet ROI Heads: combines the Hand-Object Relation (HOR) module and
    the Contrastive Spatial Refinement (CSR) module for hand contact state
    detection.
    """
    def __init__(self, cfg, input_shape):
        super(HOPNetROIHeads, self).__init__(cfg, input_shape)
        self._init_box_head(cfg, input_shape)
        self._init_mask_head(cfg, input_shape)
        self._init_keypoint_head(cfg, input_shape)
        self.csr_geometric_embedder = ContrastiveGeometricEmbedding(cfg)
        self.csr_body_refiner = RelativeSpatialLocalization(cfg)
        self._init_contact_head(cfg, input_shape)

    def _init_box_head(self, cfg, input_shape):
        # fmt: off
        pooler_resolution        = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        pooler_scales            = tuple(1.0 / input_shape[k].stride for k in self.in_features)
        sampling_ratio           = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
        pooler_type              = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE
        self.train_on_pred_boxes = cfg.MODEL.ROI_BOX_HEAD.TRAIN_ON_PRED_BOXES
        # fmt: on

        in_channels = [input_shape[f].channels for f in self.in_features]
        assert len(set(in_channels)) == 1, in_channels
        in_channels = in_channels[0]

        self.box_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        self.box_head = build_box_head(
            cfg, ShapeSpec(channels=in_channels, height=pooler_resolution, width=pooler_resolution)
        )
        self.box_predictor = FastRCNNOutputLayers(
            self.box_head.output_shape, self.num_classes, self.cls_agnostic_bbox_reg
        )

    def _init_mask_head(self, cfg, input_shape):
        # fmt: off
        self.mask_on           = cfg.MODEL.MASK_ON
        if not self.mask_on:
            return
        pooler_resolution = cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION
        pooler_scales     = tuple(1.0 / input_shape[k].stride for k in self.in_features)
        sampling_ratio    = cfg.MODEL.ROI_MASK_HEAD.POOLER_SAMPLING_RATIO
        pooler_type       = cfg.MODEL.ROI_MASK_HEAD.POOLER_TYPE
        # fmt: on

        in_channels = [input_shape[f].channels for f in self.in_features][0]

        self.mask_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        self.mask_head = build_mask_head(
            cfg, ShapeSpec(channels=in_channels, width=pooler_resolution, height=pooler_resolution)
        )

    def _init_contact_head(self, cfg, input_shape):
        self.contact_head_on = cfg.MODEL.CONTACT_HEAD_ON
        if not self.contact_head_on:
            return
        pooler_resolution = cfg.MODEL.ROI_CONTACT_HEAD.POOLER_RESOLUTION
        pooler_scales     = tuple(1.0 / input_shape[k].stride for k in self.in_features)
        sampling_ratio    = cfg.MODEL.ROI_CONTACT_HEAD.POOLER_SAMPLING_RATIO
        pooler_type       = cfg.MODEL.ROI_CONTACT_HEAD.POOLER_TYPE
        self.contact_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        self.use_intersection = cfg.MODEL.ROI_CONTACT_HEAD.USE_INTERSECTION
        in_channels = [input_shape[f].channels for f in self.in_features][0]
        self.contact_head = build_contact_head(
            cfg, ShapeSpec(channels=in_channels, width=pooler_resolution, height=pooler_resolution))

    def forward(
        self,
        images: ImageList,
        second_stream_outputs: Dict[str, torch.Tensor],
        body_boxes,
        features: Dict[str, torch.Tensor],
        proposals: List[Instances],
        targets: Optional[List[Instances]] = None,
    ) -> Tuple[List[Instances], Dict[str, torch.Tensor]]:
        """
        See :class:`ROIHeads.forward`.
        """

        del images
        if self.training:
            assert targets
            hand_boxes = [x.gt_boxes for x in targets]
            proposals = self.label_and_sample_proposals(proposals, targets)

        del targets

        if self.training:
            losses = self._forward_box(features, proposals)
            losses.update(self._forward_mask(features, proposals))
            losses.update(self._forward_keypoint(features, proposals))
            losses.update(self._forward_contact(second_stream_outputs, [body_boxes,hand_boxes], features, proposals))
            return proposals, losses
        else:
            pred_instances = self._forward_box(features, proposals)
            pred_instances = self.forward_with_given_boxes(second_stream_outputs, body_boxes, features, pred_instances)
            return pred_instances, {}

    def forward_with_given_boxes(self, second_stream_outputs, body_boxes, features, instances):
        """
        Use the given boxes in `instances` to produce other (non-box) per-ROI outputs.
        """
        assert not self.training
        assert instances[0].has("pred_boxes") and instances[0].has("pred_classes")
        instances = self._forward_mask(features, instances)
        instances = self._forward_contact(second_stream_outputs, body_boxes, features, instances)
        return instances

    def _forward_box(
        self, features: Dict[str, torch.Tensor], proposals: List[Instances]
    ) -> Union[Dict[str, torch.Tensor], List[Instances]]:
        """
        Forward logic of the box prediction branch.
        """
        features = [features[f] for f in self.in_features]
        box_features = self.box_pooler(features, [x.proposal_boxes for x in proposals])
        box_features = self.box_head(box_features)
        pred_class_logits, pred_proposal_deltas = self.box_predictor(box_features)
        del box_features

        outputs = FastRCNNOutputs(
            self.box2box_transform,
            pred_class_logits,
            pred_proposal_deltas,
            proposals,
            self.smooth_l1_beta,
        )
        if self.training:
            if self.train_on_pred_boxes:
                with torch.no_grad():
                    pred_boxes = outputs.predict_boxes_for_gt_classes()
                    for proposals_per_image, pred_boxes_per_image in zip(proposals, pred_boxes):
                        proposals_per_image.proposal_boxes = Boxes(pred_boxes_per_image)
            return outputs.losses()
        else:
            pred_instances, _ = outputs.inference(
                self.test_score_thresh, self.test_nms_thresh, self.test_detections_per_img
            )
            return pred_instances

    def _forward_mask(
        self, features: Dict[str, torch.Tensor], instances: List[Instances]
    ) -> Union[Dict[str, torch.Tensor], List[Instances]]:
        """
        Forward logic of the mask prediction branch.
        """
        if not self.mask_on:
            return {} if self.training else instances

        features = [features[f] for f in self.in_features]

        if self.training:
            proposals, _ = select_foreground_proposals(instances, self.num_classes)
            proposal_boxes = [x.proposal_boxes for x in proposals]
            mask_features = self.mask_pooler(features, proposal_boxes)
            return self.mask_head(mask_features, proposals)
        else:
            pred_boxes = [x.pred_boxes for x in instances]
            mask_features = self.mask_pooler(features, pred_boxes)
            return self.mask_head(mask_features, instances)

    def _forward_contact(self, second_stream_outputs, boxes, features, instances):
        """Run HOR and CSR modules before the contact head."""

        if not self.contact_head_on:
            return {} if self.training else instances

        feature_maps = [features[f] for f in self.in_features]
        fused_backbone = self._fuse_multiscale_features(feature_maps)
        body_boxes, gt_hand_boxes = self._parse_body_and_hand_boxes(boxes)

        if self.training:
            proposals, _ = select_foreground_proposals(instances, self.num_classes)
            proposal_boxes = [x.proposal_boxes for x in proposals]
            hand_features, _, hand_object_features = self._extract_hor_features(
                feature_maps, proposal_boxes, second_stream_outputs, use_intersection=self.use_intersection
            )
            contrastive_loss, csr_context = self._run_csr_module(
                fused_backbone, feature_maps, body_boxes, gt_hand_boxes
            )
            loss = self.contact_head(hand_features, hand_object_features, proposals, csr_context)
            if contrastive_loss is not None:
                loss["contrastive_loss"] = contrastive_loss
            return loss

        pred_boxes = [x.pred_boxes for x in instances]
        hand_features, _, hand_object_features = self._extract_hor_features(
            feature_maps, pred_boxes, second_stream_outputs, use_intersection=self.use_intersection
        )
        _, csr_context = self._run_csr_module(
            fused_backbone, feature_maps, body_boxes, pred_boxes[0]
        )
        return self.contact_head(hand_features, hand_object_features, instances, csr_context)

    def _extract_hor_features(self, features, hand_boxes, object_boxes, use_intersection=True):
        """Gather Hand-Object Relation (HOR) features for every detected hand."""
        hand_features = self.contact_pooler(features, hand_boxes)
        hand_boxes = hand_boxes[0].tensor
        object_boxes = object_boxes[0]

        object_features_per_hand = []
        union_features_per_hand = []
        for i in range(hand_boxes.shape[0]):
            hand_box = Boxes(hand_boxes[i:i+1])
            union_boxes, object_boxes = get_union_box(hand_box, object_boxes)
            object_features = self.contact_pooler(features, [object_boxes])
            hand_object_features = self.contact_pooler(features, [union_boxes])
            object_features_per_hand.append(object_features)
            union_features_per_hand.append(hand_object_features)

        return hand_features, object_features_per_hand, union_features_per_hand

    def _parse_body_and_hand_boxes(self, boxes):
        if isinstance(boxes, (list, tuple)):
            body_boxes = boxes[0]
            hand_boxes = boxes[1][0] if boxes[1] else None
        else:
            body_boxes = boxes
            hand_boxes = None
        return body_boxes, hand_boxes

    def _fuse_multiscale_features(self, features):
        height, width = features[0].size(2), features[0].size(3)
        resized = [features[0]]
        for level in features[1:]:
            resized.append(F.interpolate(level, size=(height, width), mode="bilinear", align_corners=False))
        return torch.cat(resized, dim=1)

    def _run_csr_module(self, fused_features, feature_maps, body_boxes, hand_boxes):
        """Execute the CSR module: CGE + RSL (body refinement)."""
        if hand_boxes is None:
            return (torch.tensor(0.0, device=fused_features.device) if self.training else None), None

        if self.training:
            contrastive_loss, context = self.csr_geometric_embedder(fused_features, hand_boxes)
        else:
            context = self.csr_geometric_embedder(fused_features, hand_boxes)
            contrastive_loss = None

        if context is None:
            return contrastive_loss, None

        context["gt_hand_centers"] = hand_boxes.get_centers()
        body_features = self.contact_pooler(feature_maps, [body_boxes])
        context["body_centers"] = body_boxes.get_centers()
        refined_body = self.csr_body_refiner(body_features, context)
        context["body_center_features"] = refined_body
        return contrastive_loss, context
