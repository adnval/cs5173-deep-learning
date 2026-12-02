# Training hooks for the BEVFusion Modality Dropout fine-tune.
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from torch.nn.modules.batchnorm import _BatchNorm


@HOOKS.register_module()
class FreezeBNStats(Hook):
    # Keep every BatchNorm layer in eval mode (running mean/var frozen at the pretrained values; scale and shift still
    # train). Batch size 1 gives unreliable batch statistics, and a "no LiDAR" sample has a single voxel, where
    # training-mode BatchNorm cannot run at all. Runs before every iteration because the runner calls model.train().
    def before_train_iter(self, runner, batch_idx, data_batch=None):
        for m in runner.model.modules():
            if isinstance(m, _BatchNorm): m.eval()
