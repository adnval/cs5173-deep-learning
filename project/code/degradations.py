# Degradations for the Group 12 robustness study, written as mmdet3d pipeline transforms.
# Insert them after the loaders (BEVLoadMultiViewImageFromFiles, LoadPointsFromFile, LoadPointsFromMultiSweeps)
# and before ImageAug3D, so they act on the raw 1600 x 900 images, all 10 LiDAR sweeps and the original calibration.
# Every random draw is seeded by SEED + sample index, so a condition gives the same degraded input on every run.
import cv2, numpy as np, torch
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS

SEED = 67


def sample_rng(results, salt=0):
    # Per-sample generator: same sample + same Degradation -> same noise
    idx = results.get('sample_idx', 0)
    idx = idx if isinstance(idx, int) else abs(hash(str(idx))) % (2 ** 31)
    return np.random.default_rng(SEED + 1000 * salt + idx)


def no_lidar(points):
    # One point at the origin with zero features: keeps voxelization happy with "no LiDAR"
    return points.new_point(torch.zeros((1, points.tensor.shape[1]), dtype=points.tensor.dtype))


def blank_images(results):
    results['img'] = [np.zeros_like(im) for im in results['img']]


@TRANSFORMS.register_module()
class DropPoints(BaseTransform):
    # Keep a random (1 - ratio) share of all points, keyframe and sweeps (MultiCorrupt "points reducing" with --sweep).
    # ratio = 1.0 is full LiDAR loss.
    def __init__(self, ratio):
        self.ratio = ratio

    def transform(self, results):
        pts = results['points']
        if self.ratio >= 1.0:
            results['points'] = no_lidar(pts); return results
        n = pts.tensor.shape[0]; keep = int(round(n * (1 - self.ratio)))
        idx = np.sort(sample_rng(results, 1).choice(n, keep, replace=False))
        results['points'] = pts[torch.from_numpy(idx)]
        return results


@TRANSFORMS.register_module()
class DepthNoise(BaseTransform):
    # Depth error: Gaussian noise (std sigma, metres) on each point's range, moving the point along its own ray.
    # Ranges are measured from the LiDAR origin; points that would cross the origin are clipped to 0.1 m.
    def __init__(self, sigma):
        self.sigma = sigma

    def transform(self, results):
        pts = results['points']; xyz = pts.tensor[:, :3].numpy().astype(np.float64)
        r = np.linalg.norm(xyz, axis=1); r_new = np.maximum(r + sample_rng(results, 2).normal(0, self.sigma, r.shape), 0.1)
        scale = np.where(r > 1e-6, r_new / np.maximum(r, 1e-6), 1.0)
        t = pts.tensor.clone(); t[:, :3] = torch.from_numpy(xyz * scale[:, None]).to(t.dtype)
        results['points'] = pts.new_point(t)
        return results


@TRANSFORMS.register_module()
class CalibOffset(BaseTransform):
    # Calibration offset: each camera's LiDAR-to-camera extrinsic gets its own rotation of rot_deg degrees about a
    # random axis and a translation of trans_m metres in a random direction (ranges as in Yu et al. 2022).
    # The LiDAR points and the ground truth are untouched, so only the camera-LiDAR alignment breaks.
    def __init__(self, rot_deg, trans_m):
        self.rot_deg, self.trans_m = rot_deg, trans_m

    def transform(self, results):
        rng = sample_rng(results, 3)
        # BEVFusion's loader stores one (6, 4, 4) array; mmdet3d's LoadMultiViewImageFromFiles (PETR) a list of 4x4s
        lidar2cam = np.array(results['lidar2cam'], dtype=np.asarray(results['lidar2cam'][0]).dtype)
        cam2img = []                                      # intrinsics padded to 4x4 (PETR's loader keeps them 3x3)
        for k in results['cam2img']:
            k = np.asarray(k); m = np.eye(4); m[:k.shape[0], :k.shape[1]] = k; cam2img.append(m)
        for i in range(len(lidar2cam)):
            axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
            rot, _ = cv2.Rodrigues(axis * np.radians(self.rot_deg))
            shift = rng.normal(size=3); shift = shift / np.linalg.norm(shift) * self.trans_m
            delta = np.eye(4); delta[:3, :3] = rot; delta[:3, 3] = shift
            lidar2cam[i] = (delta @ lidar2cam[i]).astype(lidar2cam.dtype)
        results['lidar2cam'] = lidar2cam
        results['cam2lidar'] = np.stack([np.linalg.inv(m) for m in lidar2cam]).astype(lidar2cam.dtype)
        results['lidar2img'] = np.stack([k @ m for k, m in zip(cam2img, lidar2cam)]).astype(lidar2cam.dtype)
        return results


@TRANSFORMS.register_module()
class MotionBlur(BaseTransform):
    # Low-quality image: linear motion blur as in MultiCorrupt (31 px kernel, Gaussian weights, sigma 6 / 10 / 13 px,
    # random angle in [-45, 45] degrees), applied to all six cameras.
    def __init__(self, sigma_px, radius=15):
        self.sigma_px, self.radius = sigma_px, radius

    def kernel(self, angle):
        x = np.arange(-self.radius, self.radius + 1); w = np.exp(-x ** 2 / (2 * self.sigma_px ** 2)); w /= w.sum()
        k = np.zeros((2 * self.radius + 1, 2 * self.radius + 1), np.float32); k[self.radius, :] = w
        M = cv2.getRotationMatrix2D((self.radius, self.radius), angle, 1.0)
        k = cv2.warpAffine(k, M, k.shape[::-1]); return k / k.sum()

    def transform(self, results):
        rng = sample_rng(results, 4)
        results['img'] = [cv2.filter2D(im, -1, self.kernel(rng.uniform(-45, 45))) for im in results['img']]
        return results


@TRANSFORMS.register_module()
class DropCamera(BaseTransform):
    # Full camera loss: all six images black.
    def transform(self, results):
        blank_images(results); return results


@TRANSFORMS.register_module()
class ModalMask(BaseTransform):
    # Modality Dropout for training (as CMT's ModalMask3D): per sample, 25% chance all images are blanked,
    # otherwise 25% chance all LiDAR points are removed. Never both.
    def __init__(self, p_img=0.25, p_pts=0.25):
        self.p_img, self.p_pts = p_img, p_pts

    def transform(self, results):
        u = np.random.rand()
        if u < self.p_img: blank_images(results)
        elif u < self.p_img + self.p_pts: results['points'] = no_lidar(results['points'])
        return results


# Condition name -> transforms inserted into the test pipeline. Names are reused in logs, tables and file names.
CONDITIONS = {
    'clean':          [],
    'points_drop_70': [dict(type='DropPoints', ratio=0.7)],
    'points_drop_80': [dict(type='DropPoints', ratio=0.8)],
    'points_drop_90': [dict(type='DropPoints', ratio=0.9)],
    'depth_0.1':      [dict(type='DepthNoise', sigma=0.1)],
    'depth_0.3':      [dict(type='DepthNoise', sigma=0.3)],
    'depth_0.5':      [dict(type='DepthNoise', sigma=0.5)],
    'calib_1deg':     [dict(type='CalibOffset', rot_deg=1.0, trans_m=0.02)],
    'calib_3deg':     [dict(type='CalibOffset', rot_deg=3.0, trans_m=0.05)],
    'blur_6px':       [dict(type='MotionBlur', sigma_px=6)],
    'blur_13px':      [dict(type='MotionBlur', sigma_px=13)],
    'no_lidar':       [dict(type='DropPoints', ratio=1.0)],
    'no_camera':      [dict(type='DropCamera')],
}
