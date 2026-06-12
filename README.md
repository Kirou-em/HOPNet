# HOPNet

This repository hosts the research code for **HOPNet: Learning Hand-Object-Person Interaction Network for Hand Contact State Detection** (ACM Multimedia 2025). HOPNet streamlines joint hand detection and contact state recognition with two key modules inspired by the paper:

* **Hand-Object Relation (HOR) module** – models spatial/semantic relations between detected hands and surrounding objects to stabilize contact cues under occlusion.
* **Contrastive Spatial Refinement (CSR) module** – enhances hand-body reasoning through contrastive geometric embedding and relative spatial enhancement, improving interpersonal contact perception in crowded scenes.

Built on Detectron2, the repo keeps the original ContactHands/100DOH dataset loaders while renaming the project package to `hopnet` to match the paper terminology. Use the provided configs to train/evaluate the two-stream HOPNet architecture.

## Contents

* Detectron2-based implementation of the two-stream HOPNet architecture (HOR + CSR modules).
* Training/evaluation scripts and dataset registration utilities for ContactHands and 100DOH splits.
* Configuration presets for the first stream (`configs/ContactHands.yaml`) and second stream (`configs/second_stream.yaml`).

### Module mapping

* **HOR (Hand-Object Relation) module** – `SpatialWeighting` and `CrossRegionAttention` classes reside in `hopnet/modeling/roi_heads/hor_module.py`, and are orchestrated by the helper `_extract_hor_features` in `hopnet/modeling/roi_heads/hopnet_roi_head.py`.
* **CSR (Contrastive Spatial Refinement) module** – `ContrastiveGeometricEmbedding`, `RelativeSpatialLocalization`, and `BidirectionalEnhancement` classes reside in `hopnet/modeling/roi_heads/csr_module.py`, and are invoked from `HOPNetROIHeads`/`ContactHead` to match the paper pipeline.

### Installation

Follow the installation instructions in [INSTALL.md](INSTALL.md).

### Folder structure

```
HOPNet/
  configs/
    ContactHands.yaml
    Base-RCNN-FPN.yaml
    mask_rcnn_R_101_FPN_3x.yaml
    second_stream.yaml

  hopnet/
    config/
      __init__.py
      config.py
    data/
      __init__.py
      build.py
      dataset_mapper.py
      detection_utils.py
    engine/
      __init__.py
      custom_arg_parser.py
      custom_predictor.py
    evaluation/
      __init__.py
      evaluator_ourdata.py
    modeling/
      __init__.py
      meta_arch/
        __init__.py
        first_stream_rcnn.py
        second_stream_rcnn.py
      roi_heads/
        __init__.py
        contact_head.py
        csr_module.py
        hopnet_roi_head.py
        hor_module.py
        second_stream_roi_head.py
    utils/
      __init__.py
      extend_utils_boxes.py

  datasets/
    load_data.py

  train_net.py
  train_net.sh
  test_net.sh
  detect.py
```

### Data format

Please see the ContactHands dataset for the required data and annotation format.

### Training

Use the following command for training:

`python train_net.py --first-config-file configs/ContactHands.yaml`

Or use the provided shell script (auto-selects the GPU with the most free memory):

`bash train_net.sh`

### Evaluation

Use the following command for evaluation:

`python train_net.py --first-config-file configs/ContactHands.yaml --eval-only MODEL.ROI_HEADS.SCORE_THRESH_TEST 0.7`

Or use the provided shell script:

`bash test_net.sh`

The parameter `MODEL.ROI_HEADS.SCORE_THRESH_TEST` is the threshold for hand detections and can take values in the range [0.0, 1.0]. While a lower threshold can increase the AP, it reduces the precision and gives poor hand detections.

### Running and visualizing results on custom images

Use the following command to run joint hand detection and contact recognition on custom images:

`python detect.py --image_dir <path to a directory containing images> --ROI_SCORE_THRESH 0.7 --sc 0.5 --pc 0.4 --oc 0.6`

The parameters `sc`, `pc`, `oc` denote thresholds for Self-Contact, Other-Person-Contact, and Object-Contact, respectively.

The thresholds are in the range [0.0, 1.0]. Lower thresholds increase the recall and higher thresholds increase precision. Choose them according to your need.

If the predicted contact state score for all three of them are less than the corresponding thresholds, the contact state No-Contact will be chosen.

The output images with hand detections and contact state visualizations will be stored in `./results/`.

## References

If you find HOPNet useful, please cite the paper below (add the dataset citation as needed when using ContactHands):

```
@inproceedings{hopnet_2025,
  title={HOPNet: Learning Hand-Object-Person Interaction Network for Hand Contact State Detection},
  author={Wei Li and Yizhao Wan and Xiao Wu and Jianshuai Wang and Penglin Dai and Zhaoquan Yuan},
  booktitle={Proceeds of the 33rd ACM International Conference on Multimedia},
  year={2025}
}
```
