# Build mmdet3d's nuScenes info files (train / val) for the scenes whose blobs are downloaded, and report the counts.
# Same steps as tools/create_data.py nuscenes, minus the ground-truth database (our pipelines do not use ObjectSample).
# Run inside the bevfusion env from ~/src/mmdetection3d:  python <this file> ~/data/nuscenes v1.0-trainval
import os, sys
sys.path.insert(0, os.getcwd())                            # tools/ lives in the mmdetection3d checkout
from tools.dataset_converters import nuscenes_converter
from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos
import mmengine

ROOT, VERSION = sys.argv[1].rstrip('/'), sys.argv[2]
MAX_SWEEPS = 10                                            # same as create_data.py

nuscenes_converter.create_nuscenes_infos(ROOT, 'nuscenes', version=VERSION, max_sweeps=MAX_SWEEPS)
for split in ['train', 'val']:
    path = f"{ROOT}/nuscenes_infos_{split}.pkl"
    update_pkl_infos('nuscenes', out_dir=ROOT, pkl_path=path)
    infos = mmengine.load(path)['data_list']
    print(f"{split}: {len(infos)} samples")
