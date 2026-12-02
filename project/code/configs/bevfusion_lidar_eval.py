# BEVFusion LiDAR-only (same LiDAR branch and head as the camera + LiDAR model, no camera branch) evaluation on
# nuScenes val under one Degradation condition. Run with run_eval.sh ... bevfusion_lidar_eval.py; env as bevfusion_eval.py.
# Only LiDAR conditions apply: the model never reads the images, so camera conditions would equal clean.
import os

_base_ = ['/home/kevin/src/mmdetection3d/projects/BEVFusion/configs/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py']   # mmengine needs a literal path here
custom_imports = dict(imports=['projects.BEVFusion.bevfusion', 'degradations', 'nusc_subset'], allow_failed_imports=False)

DATA_ROOT = os.path.expanduser(os.environ.get('NUSC_ROOT', '~/data/nuscenes/'))
NUSC_VERSION = 'v1.0-mini' if 'mini' in DATA_ROOT else 'v1.0-trainval'
COND = os.environ.get('COND', 'clean')
NUM_WORKERS = 6

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5, backend_args=None),
    dict(type='LoadPointsFromMultiSweeps', sweeps_num=9, load_dim=5, use_dim=5, pad_empty_sweeps=True,
         remove_close=True, backend_args=None),
] + __import__('degradations').CONDITIONS[COND] + [   # plain import would switch mmengine to lazy-import configs
    dict(type='PointsRangeFilter', point_cloud_range=[-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]),
    dict(type='Pack3DDetInputs', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'],
         meta_keys=['box_type_3d', 'sample_idx', 'lidar_path', 'num_pts_feats']),
]

val_dataloader = dict(
    batch_size=1, num_workers=NUM_WORKERS, persistent_workers=True,
    dataset=dict(data_root=DATA_ROOT, ann_file='nuscenes_infos_val.pkl', pipeline=test_pipeline,
                 metainfo=dict(version=NUSC_VERSION)))
test_dataloader = val_dataloader
val_evaluator = dict(data_root=DATA_ROOT, ann_file=DATA_ROOT + 'nuscenes_infos_val.pkl')
test_evaluator = val_evaluator
