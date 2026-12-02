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


def get_available_scenes(nusc):
    # Upstream only checks that the path looks like a path, so scenes from blobs we did not download slip through.
    # A blob holds whole scenes: keep a scene if its first LiDAR keyframe file is on disk.
    scenes = []
    for scene in nusc.scene:
        sample = nusc.get('sample', scene['first_sample_token'])
        lidar_path, _, _ = nusc.get_sample_data(sample['data']['LIDAR_TOP'])
        if os.path.exists(lidar_path): scenes.append(scene)
    print(f"total scene num: {len(nusc.scene)} | downloaded: {len(scenes)}")
    return scenes


nuscenes_converter.get_available_scenes = get_available_scenes
# The converter also checks every one of the 34,149 samples' LiDAR file before it looks at the scene; samples from
# scenes we did not download are dropped right after that check, so skip it (kept scenes were checked above).
nuscenes_converter.mmengine.check_file_exist = lambda *args, **kwargs: None

SPLITS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['train', 'val']   # e.g. "val" to redo one split
if len(sys.argv) <= 3:
    nuscenes_converter.create_nuscenes_infos(ROOT, 'nuscenes', version=VERSION, max_sweeps=MAX_SWEEPS)
for split in SPLITS:
    path = f"{ROOT}/nuscenes_infos_{split}.pkl"
    # The converter puts every sample outside the train scenes into val, including scenes we did not download:
    # keep only samples whose LiDAR file is on disk.
    raw = mmengine.load(path)
    raw['infos'] = [i for i in raw['infos'] if os.path.exists(i['lidar_path'])]
    mmengine.dump(raw, path)
    update_pkl_infos('nuscenes', out_dir=ROOT, pkl_path=path)
    infos = mmengine.load(path)['data_list']
    print(f"{split}: {len(infos)} samples")
