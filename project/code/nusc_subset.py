# Score nuScenes detection on the val samples we have, not the whole val split.
# We downloaded 2 of the 10 trainval blobs, so our val set is the 31 val scenes inside them (1,231 samples). The
# devkit's NuScenesEval loads ground truth for all 6,019 val samples and refuses to score a prediction file that covers
# fewer. Loaded through custom_imports, this keeps only the ground truth of the predicted samples: the same as scoring
# a val split made of our 31 scenes. Every val sample gets a prediction entry (empty if nothing is detected), so
# samples with no detections still count.
import nuscenes.eval.detection.evaluate as nusc_evaluate
from nuscenes.eval.common.data_classes import EvalBoxes

_load_prediction, _load_gt = nusc_evaluate.load_prediction, nusc_evaluate.load_gt
_predicted = set()


def load_prediction(*args, **kwargs):
    boxes, meta = _load_prediction(*args, **kwargs)
    _predicted.clear(); _predicted.update(boxes.sample_tokens)
    return boxes, meta


def load_gt(*args, **kwargs):
    gt = _load_gt(*args, **kwargs)
    if not _predicted: return gt
    kept = EvalBoxes()
    for token in gt.sample_tokens:
        if token in _predicted: kept.add_boxes(token, gt[token])
    print(f"nusc_subset: scoring {len(kept.sample_tokens)} of {len(gt.sample_tokens)} {kwargs.get('eval_split', '')} samples")
    return kept


nusc_evaluate.load_prediction, nusc_evaluate.load_gt = load_prediction, load_gt
