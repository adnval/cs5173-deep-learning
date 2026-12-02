# Trained model weights

`bevfusion_modality_dropout_6ep_fp16.pth` (78 MB, sha256 `c519576ce9cd63a8e3393e1074f79d6d6ec423523edf85e37b2f907dddf69af6`)
is our trained model: the public MMDetection3D BEVFusion (camera + LiDAR) checkpoint fine-tuned with Modality Dropout
for 6 epochs (33,072 iterations) on 5,512 nuScenes training samples (`code/configs/bevfusion_modality_dropout.py`,
`code/run_finetune.sh`, seed 67).

It holds only the model weights, stored in float16 so the file fits under GitHub's 100 MB limit
(`code/export_weights.py`); MMDetection3D casts them back to float32 when it loads them. On our 1,231 validation
samples it scores mAP 0.6941 / NDS 0.7178, against 0.6954 / 0.7183 for the full float32 training checkpoint, a gap
within run-to-run noise (about 0.002 mAP).

Evaluate it like any BEVFusion checkpoint, inside the `bevfusion` env (`code/envs/setup_bevfusion.sh`):

```bash
bash code/run_eval.sh "BEVFusion + Modality Dropout" project/weights/bevfusion_modality_dropout_6ep_fp16.pth ~/data/nuscenes clean
```
