# PETR (camera-only, six cameras, VoVNet, 800 x 320) evaluation on nuScenes val under one Degradation condition.
# Run with run_eval.sh ... petr_eval.py; env as bevfusion_eval.py. Only camera conditions apply. Calibration offset
# matters here too: PETR builds its 3D position embedding from lidar2img (from lidar2cam and cam2img).
# (DETR3D was the first choice; its head does not build with mmdet 3.2, which dropped DETRHead's transformer argument.)
import os

_base_ = ['/home/kevin/src/mmdetection3d/projects/PETR/configs/petr_vovnet_gridmask_p4_800x320.py']   # mmengine needs a literal path here
custom_imports = dict(imports=['projects.PETR.petr', 'degradations', 'nusc_subset'], allow_failed_imports=False)

DATA_ROOT = os.path.expanduser(os.environ.get('NUSC_ROOT', '~/data/nuscenes/'))
NUSC_VERSION = 'v1.0-mini' if 'mini' in DATA_ROOT else 'v1.0-trainval'
COND = os.environ.get('COND', 'clean')
NUM_WORKERS = 6

# Upstream test pipeline (load six images, resize and crop to 800 x 320), Degradation on the raw 1600 x 900 images
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True, backend_args=None),
] + __import__('degradations').CONDITIONS[COND] + [   # plain import would switch mmengine to lazy-import configs
    dict(type='ResizeCropFlipImage', training=False,
         data_aug_conf={'resize_lim': (0.47, 0.625), 'final_dim': (320, 800), 'bot_pct_lim': (0.0, 0.0),
                        'rot_lim': (0.0, 0.0), 'H': 900, 'W': 1600, 'rand_flip': True}),
    dict(type='Pack3DDetInputs', keys=['img']),
]

val_dataloader = dict(
    batch_size=1, num_workers=NUM_WORKERS, persistent_workers=True,
    dataset=dict(data_root=DATA_ROOT, ann_file='nuscenes_infos_val.pkl', pipeline=test_pipeline,
                 metainfo=dict(version=NUSC_VERSION)))
test_dataloader = val_dataloader
val_evaluator = dict(data_root=DATA_ROOT, ann_file=DATA_ROOT + 'nuscenes_infos_val.pkl')
test_evaluator = val_evaluator
