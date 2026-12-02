# Clean vs degraded inputs for one nuScenes val frame, made with the same transforms as the experiments (degradations.py).
# Top: front camera with LiDAR points projected (clean / calibration offset 3 deg + 5 cm) and motion blur (sigma 13 px).
# Bottom: bird's-eye view of the LiDAR keyframe: clean / 90% of points dropped / depth error sigma 0.5 m.
# Run inside the bevfusion env:  python make_samples.py [nusc_root] [val index]   -> results/figs/degradation_samples.png
import os, sys, copy
import numpy as np, cv2, torch, mmengine, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mmdet3d.structures import LiDARPoints
from degradations import DropPoints, DepthNoise, CalibOffset, MotionBlur

ROOT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/data/nuscenes")
IDX = int(sys.argv[2]) if len(sys.argv) > 2 else 200          # a busy city frame
CAM = "CAM_FRONT"; BEV_RANGE = 30                                # metres shown around the car
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs", "degradation_samples.png")

info = mmengine.load(f"{ROOT}/nuscenes_infos_val.pkl")["data_list"][IDX]
pts = np.fromfile(f"{ROOT}/samples/LIDAR_TOP/{info['lidar_points']['lidar_path']}", dtype=np.float32).reshape(-1, 5)
cams = list(info["images"])
img = cv2.cvtColor(cv2.imread(f"{ROOT}/samples/{CAM}/{info['images'][CAM]['img_path']}"), cv2.COLOR_BGR2RGB)


def pad4(k):
    m = np.eye(4); k = np.array(k); m[:k.shape[0], :k.shape[1]] = k; return m


results = dict(sample_idx=info["sample_idx"], points=LiDARPoints(torch.from_numpy(pts), points_dim=5),
               img=[img.astype(np.float32)], lidar2cam=np.stack([np.array(info["images"][c]["lidar2cam"]) for c in cams]),
               cam2img=np.stack([pad4(info["images"][c]["cam2img"]) for c in cams]))
ci = cams.index(CAM)
calib = CalibOffset(3.0, 0.05).transform(copy.deepcopy(results))
blur = MotionBlur(13).transform(copy.deepcopy(results))["img"][0].clip(0, 255).astype(np.uint8)
dropped = DropPoints(0.9).transform(copy.deepcopy(results))["points"].tensor.numpy()
noisy = DepthNoise(0.5).transform(copy.deepcopy(results))["points"].tensor.numpy()


def project(lidar2cam, cam2img):
    # LiDAR points -> pixel coordinates and depth for the points in front of the camera and inside the image
    xyz1 = np.c_[pts[:, :3], np.ones(len(pts))]; uvz = (cam2img @ lidar2cam @ xyz1.T).T
    z = uvz[:, 2]; ok = z > 1; u, v = uvz[ok, 0] / z[ok], uvz[ok, 1] / z[ok]
    inside = (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
    return u[inside], v[inside], z[ok][inside]


fig, axes = plt.subplots(2, 3, figsize=(15, 7.2))
for ax, (title, l2c) in zip(axes[0, :2], [("Clean: LiDAR points on the front camera", results["lidar2cam"][ci]),
                                          ("Calibration offset (3°, 5 cm)", calib["lidar2cam"][ci])]):
    u, v, z = project(l2c, results["cam2img"][ci])
    ax.imshow(img); ax.scatter(u, v, c=np.minimum(z, 40), cmap="viridis_r", s=2.5, lw=0); ax.set_title(title, fontsize=11)
axes[0, 2].imshow(blur); axes[0, 2].set_title("Motion blur (σ 13 px)", fontsize=11)
for ax, (title, p) in zip(axes[1], [(f"Clean LiDAR ({len(pts):,} points)", pts),
                                    (f"90% of points dropped ({len(dropped):,} left)", dropped),
                                    ("Depth error (σ 0.5 m along each ray)", noisy)]):
    ax.scatter(p[:, 0], p[:, 1], s=0.3, c="#1f1f1f", lw=0); ax.set_aspect("equal")
    ax.set_xlim(-BEV_RANGE, BEV_RANGE); ax.set_ylim(-BEV_RANGE, BEV_RANGE); ax.set_title(title, fontsize=11)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
for ax in axes[0]: ax.axis("off")
plt.tight_layout(); os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.savefig(OUT, dpi=150, bbox_inches="tight"); print("saved", OUT, "| sample", info["token"])
