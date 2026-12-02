# DETR3D (camera-only, six cameras, ResNet-101 + DCN) evaluation on nuScenes val under one Degradation condition.
# Run with run_eval.sh ... detr3d_eval.py; env as bevfusion_eval.py. Only camera conditions apply. Calibration offset
# matters here too: DETR3D projects its 3D queries into the images with lidar2img, built from lidar2cam and cam2img.
import os

_base_ = ['/home/kevin/src/mmdetection3d/projects/DETR3D/configs/detr3d_r101_gridmask.py']   # mmengine needs a literal path here
custom_imports = dict(imports=['projects.DETR3D.detr3d', 'degradations', 'nusc_subset'], allow_failed_imports=False)

DATA_ROOT = os.path.expanduser(os.environ.get('NUSC_ROOT', '~/data/nuscenes/'))
NUSC_VERSION = 'v1.0-mini' if 'mini' in DATA_ROOT else 'v1.0-trainval'
COND = os.environ.get('COND', 'clean')
NUM_WORKERS = 6

# Upstream test pipeline (load six images, keep them at 1600 x 900), Degradation after loading
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True, num_views=6, backend_args=None),
] + __import__('degradations').CONDITIONS[COND] + [   # plain import would switch mmengine to lazy-import configs
    dict(type='MultiViewWrapper',
         transforms=[dict(type='RandomResize3D', scale=(1600, 900), ratio_range=(1., 1.), keep_ratio=True)]),
    dict(type='Pack3DDetInputs', keys=['img']),
]

val_dataloader = dict(
    batch_size=1, num_workers=NUM_WORKERS, persistent_workers=True,
    dataset=dict(data_root=DATA_ROOT, ann_file='nuscenes_infos_val.pkl', pipeline=test_pipeline,
                 metainfo=dict(version=NUSC_VERSION)))
test_dataloader = val_dataloader
val_evaluator = dict(data_root=DATA_ROOT, ann_file=DATA_ROOT + 'nuscenes_infos_val.pkl')
test_evaluator = val_evaluator
