# Fine-tune the public BEVFusion (camera + LiDAR) checkpoint with Modality Dropout (ModalMask in degradations.py).
# Run with project/code/run_finetune.sh, which sets PYTHONPATH, NUSC_ROOT, EPOCHS and LOAD_FROM.
# Single RTX 4070 Ti SUPER: batch size 1, mixed precision, no CBGS resampling (it would make an epoch ~4.5x longer).
import os

_base_ = ['/home/kevin/src/mmdetection3d/projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py']   # mmengine needs a literal path here
custom_imports = dict(imports=['projects.BEVFusion.bevfusion', 'degradations', 'hooks'], allow_failed_imports=False)

DATA_ROOT = os.path.expanduser(os.environ.get('NUSC_ROOT', '~/data/nuscenes/'))
NUSC_VERSION = 'v1.0-mini' if 'mini' in DATA_ROOT else 'v1.0-trainval'
EPOCHS = int(os.environ.get('EPOCHS', '3'))                # set from the timed first epoch
LR = 1e-5                                                  # upstream 2e-4 at batch 32 -> ~6e-6 at batch 1; rounded up
P_IMG = P_PTS = float(os.environ.get('MD_P', '0.25'))      # Modality Dropout rates (as CMT); MD_P=0 is the control run
FREEZE_IMG = os.environ.get('FREEZE_IMG', '0') == '1'      # freeze the Swin image backbone if memory runs out
NUM_WORKERS = 6
load_from = os.path.expanduser(os.environ.get('LOAD_FROM', ''))
randomness = dict(seed=67)

class_names = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle', 'pedestrian',
               'traffic_cone']
point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
data_prefix = dict(pts='samples/LIDAR_TOP', CAM_FRONT='samples/CAM_FRONT', CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
                   CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT', CAM_BACK='samples/CAM_BACK',
                   CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT', CAM_BACK_LEFT='samples/CAM_BACK_LEFT', sweeps='sweeps/LIDAR_TOP')

# Upstream train pipeline (augmentations kept, unused GridMask dropped), with ModalMask after loading
train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True, color_type='color', backend_args=None),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5, backend_args=None),
    dict(type='LoadPointsFromMultiSweeps', sweeps_num=9, load_dim=5, use_dim=5, pad_empty_sweeps=True,
         remove_close=True, backend_args=None),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='ModalMask', p_img=P_IMG, p_pts=P_PTS),
    dict(type='ImageAug3D', final_dim=[256, 704], resize_lim=[0.38, 0.55], bot_pct_lim=[0.0, 0.0], rot_lim=[-5.4, 5.4],
         rand_flip=True, is_train=True),
    dict(type='BEVFusionGlobalRotScaleTrans', scale_ratio_range=[0.9, 1.1], rot_range=[-0.78539816, 0.78539816],
         translation_std=0.5),
    dict(type='BEVFusionRandomFlip3D'),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(type='Pack3DDetInputs', keys=['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes', 'gt_labels'],
         meta_keys=['cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar', 'ori_lidar2img', 'img_aug_matrix',
                    'box_type_3d', 'sample_idx', 'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
                    'pcd_scale_factor', 'pcd_trans', 'lidar_aug_matrix', 'num_pts_feats']),
]

model = dict(img_backbone=dict(frozen_stages=4 if FREEZE_IMG else -1))

train_dataloader = dict(
    _delete_=True, batch_size=1, num_workers=NUM_WORKERS, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='NuScenesDataset', data_root=DATA_ROOT, ann_file='nuscenes_infos_train.pkl',
                 pipeline=train_pipeline, metainfo=dict(classes=class_names, version=NUSC_VERSION),
                 modality=dict(use_lidar=True, use_camera=True), test_mode=False, data_prefix=data_prefix,
                 use_valid_flag=True, box_type_3d='LiDAR'))

# Iteration-based, so a crashed run resumes at the exact iteration and learning rate (run_finetune.sh retries).
# One epoch = one pass over our train samples at batch size 1.
TRAIN_SAMPLES = int(os.environ.get('TRAIN_SAMPLES', '5512'))   # make_infos.py count for blobs 01 + 02
ITERS = EPOCHS * TRAIN_SAMPLES
train_cfg = dict(_delete_=True, type='IterBasedTrainLoop', max_iters=ITERS, val_interval=ITERS + 1)  # eval: run_eval.sh
val_cfg = None; val_dataloader = None; val_evaluator = None

optim_wrapper = dict(_delete_=True, type='AmpOptimWrapper', loss_scale='dynamic',
                     optimizer=dict(type='AdamW', lr=LR, weight_decay=0.01), clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=200),
    dict(type='CosineAnnealingLR', begin=0, T_max=ITERS, end=ITERS, by_epoch=False, eta_min_ratio=0.01),
]
log_processor = dict(by_epoch=False)
default_hooks = dict(logger=dict(type='LoggerHook', interval=50),
                     checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=500, max_keep_ckpts=2))
custom_hooks = [dict(type='FreezeBNStats')]                # batch size 1: keep pretrained BatchNorm statistics
