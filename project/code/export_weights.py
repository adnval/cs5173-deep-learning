# Export the submission weights from the final Modality Dropout fine-tune checkpoint: model weights only (no optimizer
# state), once in float32 and once in float16. float16 is ~82 MB, under GitHub's 100 MB file limit; mmengine casts it
# back to the model's float32 on load. Check it scores the same as the full checkpoint before submitting it.
# Run inside the bevfusion env:  python export_weights.py ~/runs/ft_md/iter_33072.pth <out_dir>
import os, sys, hashlib
import torch

SRC, OUT_DIR = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
NAME = "bevfusion_modality_dropout_6ep"
ckpt = torch.load(SRC, map_location="cpu")
state = ckpt["state_dict"]
meta = dict(source=os.path.basename(SRC), iterations=ckpt["meta"].get("iter"), seed=67,
            note="BEVFusion camera+LiDAR fine-tuned with Modality Dropout (p_img 0.25, p_pts 0.25) on 5,512 nuScenes samples")
os.makedirs(OUT_DIR, exist_ok=True)
for suffix, cast in [("fp32", lambda t: t), ("fp16", lambda t: t.half() if t.is_floating_point() else t)]:
    path = os.path.join(OUT_DIR, f"{NAME}_{suffix}.pth")
    out = type(state)((k, cast(v)) for k, v in state.items())
    out._metadata = state._metadata                       # module versions: without them mmdet3d's spconv loader
    torch.save(dict(state_dict=out, meta=meta), path)     # takes the weights for the old layout and permutes them
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"{path} | {os.path.getsize(path) / 2**20:.1f} MB | {len(state)} tensors | sha256 {sha[:16]}")
print(f"parameters: {sum(v.numel() for v in state.values() if v.is_floating_point()):,}")
