# CenterPoint (LiDAR-only, voxel 0.075 m, circle NMS) evaluation on nuScenes val under one Degradation condition.
# Run with run_eval.sh ... centerpoint_eval.py; env as bevfusion_eval.py. Only LiDAR conditions apply.
import os

_base_ = ['/home/kevin/src/mmdetection3d/configs/centerpoint/centerpoint_voxel0075_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py']   # mmengine needs a literal path here
custom_imports = dict(imports=['degradations', 'nusc_subset'], allow_failed_imports=False)

DATA_ROOT = os.path.expanduser(os.environ.get('NUSC_ROOT', '~/data/nuscenes/'))
NUSC_VERSION = 'v1.0-mini' if 'mini' in DATA_ROOT else 'v1.0-trainval'
COND = os.environ.get('COND', 'clean')
NUM_WORKERS = 6

# Upstream test pipeline (its MultiScaleFlipAug3D is a no-op wrapper: scale 1, no flip), Degradation after loading
test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5, backend_args=None),
    dict(type='LoadPointsFromMultiSweeps', sweeps_num=9, use_dim=[0, 1, 2, 3, 4], pad_empty_sweeps=True,
         remove_close=True, backend_args=None),
] + __import__('degradations').CONDITIONS[COND] + [   # plain import would switch mmengine to lazy-import configs
    dict(type='MultiScaleFlipAug3D', img_scale=(1333, 800), pts_scale_ratio=1, flip=False,
         transforms=[dict(type='GlobalRotScaleTrans', rot_range=[0, 0], scale_ratio_range=[1., 1.],
                          translation_std=[0, 0, 0]),
                     dict(type='RandomFlip3D'),
                     dict(type='PointsRangeFilter', point_cloud_range=[-54, -54, -5.0, 54, 54, 3.0])]),
    dict(type='Pack3DDetInputs', keys=['points']),
]

val_dataloader = dict(
    batch_size=1, num_workers=NUM_WORKERS, persistent_workers=True,
    dataset=dict(data_root=DATA_ROOT, ann_file='nuscenes_infos_val.pkl', pipeline=test_pipeline,
                 metainfo=dict(version=NUSC_VERSION)))
test_dataloader = val_dataloader
val_evaluator = dict(data_root=DATA_ROOT, ann_file=DATA_ROOT + 'nuscenes_infos_val.pkl')
test_evaluator = val_evaluator
