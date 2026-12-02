# L10: CNN application

Source: `lectures/CS5173_6073_Lecture10.pdf` (28 pages; mostly image, read from rendered pages)
Keywords: object detection, bounding box, IoU, precision, recall, PR curve, average precision, mAP, non-maximum suppression, NMS, R-CNN, SPPNet, Fast R-CNN, Faster R-CNN, RPN, anchor boxes, YOLO loss, Mask R-CNN, RoIAlign, U-Net, semantic vs instance segmentation
Use when: defining/computing IoU, precision/recall, AP/mAP, implementing NMS, explaining two-stage vs single-shot detectors, anchors/RPN, YOLO loss, RoI pooling vs RoIAlign, segmentation architectures; project evaluation (nuScenes mAP/NDS)

Deck subtitle: "Object: Object detection and segmentation" (p. 1).

## Background (p. 2)
- Detection: interested in specific objects and their positions in the image. Applications: self-driving, detecting abnormal objects.
- Bounding boxes describe the spatial location of an object: **position, class, and confidence** (how likely it is to be at that location).
- Two box encodings on the slide: corners $(x_1,y_1)$ top-left and $(x_2,y_2)$ bottom-right; or (center x, center y), height, width. Image y-axis points down.

## Datasets (pp. 3-4)
- PASCAL VOC: 20 classes, 11,530 training images, 27,450 annotated objects (http://host.robots.ox.ac.uk/pascal/VOC/).
- MS COCO: annotated images with instance masks (cocodataset.org).

## Evaluation metrics (pp. 5-7)
- TP: correct detection — object is there and the prediction's IoU with the ground-truth box is **above the threshold**.
- FP: incorrect detection — either the object is there but IoU < threshold, or the object is not there and the model detects one.
- FN: a ground truth missed by the detector (no prediction for it).
- $$\text{Precision}=\frac{\text{correct predictions}}{\text{total predictions}}=\frac{TP}{TP+FP}\quad(\text{high precision} \leftrightarrow \text{low FP rate})$$
  $$\text{Recall}=\frac{\text{correct predictions}}{\text{total ground truth}}=\frac{TP}{TP+FN}\quad(\text{high recall} \leftrightarrow \text{low FN rate})$$
- PR curve: tradeoff between precision and recall for different (confidence) thresholds.
- $$\text{IoU}=\frac{\text{Area of Overlap}}{\text{Area of Union}}$$
- Pipeline (p. 7): Predictions + Ground truth → IoU calculation → TP/FP/FN → Precision, Recall → PR curve → Average precision.
- $$\text{AP}=\int_{r=0}^{1}p(r)\,dr\quad(\text{area under the PR curve}),\qquad \text{mAP}=\frac{1}{k}\sum_{i=1}^{k}\text{AP}_i\ \ (\text{average over all } k \text{ classes})$$

## Non-maximum suppression (p. 8)
- "Suppress the ones that are not maximum": eliminate predicted boxes that overlap with the highest-score box.
- Example: four boxes on one dog with scores 0.92, 0.68, 0.65, 0.51 → keep 0.92, drop the rest.
- Algorithm (standard greedy form of the slide's description): sort by score; take the top box; remove all remaining boxes with IoU > threshold to it; repeat on what is left; run per class.

## R-CNN (Region-based CNN, ~2014, Ross Girshick) (pp. 9-11)
- First introduction of CNNs to object detection. Key is region proposals used to localize objects.
- Steps: 1) input image, 2) extract ~2k region proposals with **selective search**, 3) warp each region and compute CNN features, 4) classify regions (e.g. "aeroplane? no / person? yes").
- Selective search: region proposal algorithm based on pixel intensities — initial over-segmentation, regions merged over iterations, boxes around merged regions (p. 10).
- Warping each proposal to a fixed size changes object geometry → unwanted distortion (lighthouse example, p. 11).

## Spatial pyramid pooling (SPPNet, ~2015, Kaiming He) (pp. 12-13)
- R-CNN: 1 CNN per region (2000 CNN passes). SPP-net & Fast R-CNN: **1 CNN on the entire image**, extract features from feature-map regions, classify region features → two orders of magnitude speed up.
- SPP layer: pool the conv5 map (arbitrary size) into 4×4, 2×2 and 1×1 grids and concatenate → fixed-length vector for fc6/fc7.
- Example: 224×224 image → conv output 13×13×256 → SPP output $(16+4+1)\times256=5376$. Different image sizes, same output size.

## Fast R-CNN (~2015, Ross Girshick) (p. 14)
- Image + RoIs into a fully convolutional net → conv feature map; each RoI is projected onto the map and **RoI pooling** produces a fixed-size feature map → FCs → RoI feature vector.
- Two outputs per RoI: softmax class probabilities and per-class bounding-box regression offsets. Trained end-to-end with a multi-task loss.

## Faster R-CNN (~2016, Ren, He, Girshick, Sun) (pp. 15-17)
- Faster R-CNN = Fast R-CNN + RPN. Region proposals computed by a CNN on GPU → complete end-to-end model.
- Region Proposal Network: a small ConvNet sliding over the shared feature map; each sliding-window position has **9 anchor boxes** (k anchors); intermediate 256-d layer → cls layer with $2k$ scores (object / not) and reg layer with $4k$ coordinates. "Anchor – central points of the sliding window"; RoIs generated, then RoI pooling → per-RoI multiclass classification + box regressor.
- Loss (p. 17):
  $$L(\{p_i\},\{t_i\})=\frac{1}{N_{cls}}\sum_i L_{cls}(p_i,p_i^*)+\lambda\frac{1}{N_{reg}}\sum_i p_i^*\,L_{reg}(t_i,t_i^*)$$
  $p_i$ predicted objectness of anchor $i$, $p_i^*\in\{0,1\}$ its label (regression only counts for positive anchors), $t_i$ predicted box parameters, $t_i^*$ target.

## YOLO (you only look once) (pp. 18-20)
- Divide the image into an $S\times S$ grid. Each cell predicts $B$ boxes $(x,y,w,h)$, $B$ confidences $C=\Pr(\text{Object})\cdot\text{IOU}^{truth}_{pred}$, and $C$ conditional class probabilities $\Pr(\text{Class}_i\mid\text{Object})$. Total output $S\times S\times(B\cdot5+C)$.
- Test time class-specific confidence: $\Pr(\text{Class}_i\mid\text{Object})\cdot\Pr(\text{Object})\cdot\text{IOU}^{truth}_{pred}=\Pr(\text{Class}_i)\cdot\text{IOU}^{truth}_{pred}$.
- Loss (p. 19):
  $$\begin{aligned}
  &\lambda_{coord}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}^{obj}_{ij}\big[(x_i-\hat x_i)^2+(y_i-\hat y_i)^2\big]
  +\lambda_{coord}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}^{obj}_{ij}\Big[(\sqrt{w_i}-\sqrt{\hat w_i})^2+(\sqrt{h_i}-\sqrt{\hat h_i})^2\Big]\\
  &+\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}^{obj}_{ij}(C_i-\hat C_i)^2
  +\lambda_{noobj}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}^{noobj}_{ij}(C_i-\hat C_i)^2
  +\sum_{i=0}^{S^2}\mathbb{1}^{obj}_{i}\sum_{c\in\text{classes}}(p_i(c)-\hat p_i(c))^2
  \end{aligned}$$
  $\mathbb{1}^{obj}_i$: object appears in cell $i$; $\mathbb{1}^{obj}_{ij}$: the $j$-th box predictor in cell $i$ is "responsible" for that prediction.
  - Lines 1-2 coordinates; line 3 confidence for boxes containing an object; line 4 confidence for boxes without an object; line 5 class prediction.
  - $\lambda$ are balancing factors: many boxes contain no object, their confidence targets are 0, which makes the network unstable or diverge → down-weight with $\lambda_{noobj}=0.5$.
  - A small offset matters more for a small box than a big one → square root on $w$ and $h$.
- Inference (p. 20): threshold low-score boxes, then NMS on the rest. Limitations: bad for multiple objects in one grid cell or close together; bad generalization to unusual aspect ratios.

## Compare (p. 21) — VOC2007 test mAP vs speed
| Detector | Type | mAP | fps |
|---|---|---|---|
| R-CNN (Girshick 2014) | two-stage | 66% | 0.02 |
| Fast R-CNN (Girshick 2015) | two-stage | 70% | 0.4 |
| Faster R-CNN (Ren 2015) | two-stage | 73% | 7 |
| YOLO (Redmon 2016) | single shot | 66% | 21 |
| SSD300 | single shot | 77% | 46 |
| SSD512 | single shot | 80% | 19 |
Two-stage = box proposal + post-classify; single shot = one network pass.

## Segmentation (pp. 22-23)
- Semantic segmentation: a class label per pixel (all people = "Person"). Instance segmentation: also separates instances (Person 1 … Person 5).
- Label format: an H×W map of class indices (1 Person, 2 Purse, 3 Plants/Grass, 4 Sidewalk, 5 Building/Structures), equivalently one-hot as H×W×classes channels.

## Mask R-CNN (pp. 24-25)
- Detection, instance segmentation, pose estimation. Faster R-CNN extension: adds a branch predicting a class-specific object mask (small conv head) in parallel with the existing box regressor and classifier; changes RoI Pooling to **RoIAlign**.
- RoIAlign example (p. 25): an RoI of 6.25 × 4.53 feature-map cells (non-integer boundaries) is divided into a 3×3 grid of bins without rounding; inside each bin sample points (4 dots shown: 0.14, 0.21, 0.51, …) are computed by bilinear interpolation of neighboring cell values, then pooled to give one value per bin of the 3×3 output.

## U-Net (p. 26)
- Encoder-decoder "U": input tile 572×572×1; each level conv 3×3 + ReLU twice (unpadded, so 572→570→568), max pool 2×2 down; channels 64 → 128 → 256 → 512 → 1024 (bottom 32²→30²→28²). Decoder: up-conv 2×2, concatenate the cropped encoder map ("copy and crop" skip connections), two conv 3×3. Final conv 1×1 → output segmentation map 388×388×2.

## Pose estimation (p. 27)
- OpenPose on the CMU Panoptic Studio dataset (github.com/CMU-Perceptual-Computing-Lab/openpose). Next class: sequence modeling (p. 28).

## Slide typos and gotchas
- p. 6: "correct precition" = correct predictions. "Intersection over union" is the correct name (slide image text says "Area of Overlap / Area of Union").
- AP integral is the idealized definition; in practice the PR curve is made monotone and sampled (VOC 11-point or all-point interpolation, COCO 101-point averaged over IoU 0.50:0.05:0.95). Reported numbers depend on which convention is used.
- Precision/recall here are computed by ranking detections by confidence and sweeping a score threshold; the IoU threshold (e.g. 0.5) that defines a TP is a separate parameter.
- YOLO slide says "λ=0.5": that is $\lambda_{noobj}$; the paper's $\lambda_{coord}=5$.
- The slide dates Faster R-CNN ~2016 (NIPS 2015 paper, PAMI 2016); the compare chart says "Ren 2015".
- "Anchor – central points of the sliding window": an anchor is a reference box (scale + aspect ratio) centered at that point, not just a point.

## Beyond the slides
- IoU for axis-aligned corners: $\text{inter}=\max(0,\min(x_2,x_2')-\max(x_1,x_1'))\cdot\max(0,\min(y_2,y_2')-\max(y_1,y_1'))$; $\text{IoU}=\text{inter}/(A+A'-\text{inter})$.
- YOLOv1 defaults: $S=7$, $B=2$, $C=20$ (VOC) → 7×7×30 output.
- Faster R-CNN anchors: 3 scales (128², 256², 512²) × 3 aspect ratios (1:2, 1:1, 2:1) = 9; $L_{cls}$ is log loss, $L_{reg}$ is smooth L1 on $t=(\frac{x-x_a}{w_a},\frac{y-y_a}{h_a},\log\frac{w}{w_a},\log\frac{h}{h_a})$. Positive anchor: IoU > 0.7 with a GT; negative: < 0.3.
- Feature Pyramid Networks (FPN) are now standard for multi-scale detection; focal loss (RetinaNet) addresses the foreground/background imbalance that YOLO handles with $\lambda_{noobj}$.
- **3D generalization:** 3D boxes are $(x,y,z,w,l,h,\theta)$ (+ velocity on nuScenes). 3D IoU = intersection volume / union volume of rotated cuboids; BEV IoU uses the rotated footprint polygon. KITTI AP uses 3D/BEV IoU thresholds (0.7 car, 0.5 ped/cyclist).
- **nuScenes detection metrics:** a match is defined by **2D center distance on the ground plane**, not IoU, with thresholds $\mathbb{D}=\{0.5,1,2,4\}$ m. AP is the area under the PR curve restricted to recall and precision > 10%; $\text{mAP}=\frac{1}{|\mathbb{C}||\mathbb{D}|}\sum_{c\in\mathbb{C}}\sum_{d\in\mathbb{D}}\text{AP}_{c,d}$ over 10 classes. True-positive errors at $d=2$ m: mATE (translation, m), mASE (scale, $1-$IoU after aligning center and yaw), mAOE (yaw, rad), mAVE (velocity, m/s), mAAE (attribute, $1-$acc). $$\text{NDS}=\frac{1}{10}\Big[5\,\text{mAP}+\sum_{\text{mTP}\in\mathbb{TP}}\big(1-\min(1,\text{mTP})\big)\Big]$$
- **NMS in 3D:** rotated BEV-IoU NMS per class, or "circle NMS" on center distance (CenterPoint); query-based heads (TransFusion, CMT) with Hungarian matching are largely NMS-free, though BEVFusion/TransFusion configs still allow optional NMS.

## Project relevance
- Evaluation: the project reports nuScenes mAP and NDS. The TP/FP/FN → PR curve → AP → mAP pipeline on p. 7 is exactly what nuScenes runs, except the TP criterion swaps IoU ≥ τ for center distance ≤ d and averages over 4 distances; NDS adds the 5 TP-error terms (see Beyond the slides). When comparing to 2D/KITTI results, note the different matching criterion.
- Detector design lineage: anchors/RPN (Faster R-CNN) → anchor-based 3D heads (SECOND/PointPillars); YOLO's grid-cell "responsible predictor" → CenterPoint/TransFusion heatmap heads on a BEV grid; RoI pooling/RoIAlign → 3D RoI feature extraction in two-stage LiDAR detectors and image-feature sampling at projected points (DeepInteraction, CMT position encodings). (Beyond the slides)
- Segmentation: PointPainting projects LiDAR points into the camera image and appends per-pixel **semantic segmentation** scores (from a DeepLab-style network) to each point before a LiDAR detector — a direct use of this lecture's semantic segmentation output. BEVFusion's BEV map segmentation head is a U-Net/FPN-style dense prediction on the BEV grid. (Beyond the slides)
