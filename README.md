# Does Long-Tailed Training Preserve Localization? Testing the Premise of CSSFE

Course project for CSI5341 (Computer Vision), University of Ottawa.
Authors: Yelly Camara, Joyce Oludele

## Overview

The CSSFE paper (Du et al., ICCV 2025) on long-tailed multi-label classification assumes that a model trained on long-tailed data still localizes objects correctly, and mainly loses confidence. The paper supports this with a Spearman correlation between the class activation maps (CAMs) of a model trained on long-tailed data and one trained on balanced data.

Correlation only shows that two maps are similar, not that they land on the object. This project tests the premise directly by measuring localization against COCO ground-truth boxes:

- **Pointing accuracy:** is the brightest pixel of the CAM inside a ground-truth box of that class?
- **CAM–box IoU:** overlap between the CAM region (pixels at or above 50% of the peak) and the ground-truth boxes.

## Main result

Tail classes, mean ± SD over 5 seeds:

| Metric            | Balanced      | Long-tailed   | Difference | p-value  |
|-------------------|---------------|---------------|------------|----------|
| Pointing accuracy | 0.505 ± 0.007 | 0.420 ± 0.012 | +0.085     | < 0.0001 |
| CAM–box IoU       | 0.156 ± 0.002 | 0.108 ± 0.007 | +0.048     | < 0.0001 |

For tail classes, the long-tailed model's CAMs land on the object less often, and its pointing accuracy is no better than a baseline that always points at the image centre (0.427). For head and medium classes, both models localize similarly. In our setup, the premise does not hold for tail classes.

## Method

- **Model:** the analysis model from Section 3.2 of the CSSFE paper: an ImageNet-pretrained ResNet-50, followed by a 1×1 convolution that produces one CAM per class. Class scores are the spatial average of each CAM.
- **Training data:** COCO-LT (from the Distribution-Balanced Loss paper) and a label-balanced subset of COCO 2017 train of the same size (about 1,900 images each).
- **Test data:** COCO val2017, with classes split into head, medium and tail as in COCO-LT. Crowd annotations are excluded.
- **Training:** 224×224 images, BCE loss, Adam (learning rate 1e-4, weight decay 1e-4), batch size 8, 10 epochs, 5 seeds per model.
- **Statistics:** two-sided Welch's t-test across seeds for each metric, with a Bonferroni correction over all metrics.
- **Baseline:** a fixed Gaussian blob centred on the image, used as the CAM for every image and class.

## Repository structure

```
analysis.ipynb               Training, evaluation, statistical tests, baseline and figures
create_balanced_coco.ipynb   Builds the balanced COCO training subset
coco.py, custom.py,          Dataset code adapted from the Distribution-Balanced Loss repository, mllt/
registry.py, class_names.py
cam_paper_style.png          CAM examples figure
```

## Setup

1. Install the requirements:
   ```
   pip install torch torchvision pycocotools numpy pandas scipy scikit-learn matplotlib pillow
   ```
2. Download COCO 2017 (train and val images, plus the 2017 train/val annotations) from https://cocodataset.org and arrange it like this:
   ```
   data/
     annotations/instances_train2017.json
     annotations/instances_val2017.json
     train2017/
     val2017/
   ```
3. Get the COCO-LT files from the Distribution-Balanced Loss repository. The image ids and class split are included in that repository under `appendix/`:
   ```
   git clone https://github.com/wutong16/DistributionBalancedLoss.git
   mkdir -p appendix/coco
   cp -r DistributionBalancedLoss/appendix/coco/longtail2017 appendix/coco/
   ```
   This gives:
   ```
   appendix/
     coco/
       longtail2017/
         class_freq.pkl
         class_split.pkl
         img_id.pkl
   ```

4. Run `create_balanced_coco.ipynb` to build the balanced training subset. It creates `data/balanced_data/balanced_coco_train.json`.
5. Run `analysis.ipynb`.

The notebook runs on CUDA, Apple Silicon (MPS) or CPU.

## Acknowledgements

- Du et al., CSSFE, ICCV 2025.
- Wu et al., Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets, ECCV 2020. COCO-LT files and dataset code adapted from https://github.com/wutong16/DistributionBalancedLoss
- COCO dataset: Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014.