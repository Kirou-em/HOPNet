# Installation

This code is based on [Detectron2](https://github.com/facebookresearch/detectron2).

#### Create a new conda environment:

```conda create -n hopnet python=3.8```

```conda activate hopnet```

#### Install the following dependencies:

```conda install pytorch==1.11.0 torchvision==0.12.0 cudatoolkit=11.3 -c pytorch```

```python -m pip install python-dateutil==2.8.2 pycocotools==2.0.7```

```python -m pip install opencv-python==4.8.1.78 ipython==8.12.3 scipy==1.10.1 scikit-image==0.21.0 numpy==1.19.2 pillow==9.1.0```

#### Clone Detectron2 v0.1.1 and install the following commit (using other commit can give errors):

```git clone https://github.com/facebookresearch/detectron2.git --branch v0.1.1 detectron2_v0.1.1```

```cd detectron2_v0.1.1```

```git checkout db1614e```

```python -m pip install -e```

#### Clone this HOPNet repository:

```git clone <HOPNET_REPO_URL>```

```cd HOPNet```
