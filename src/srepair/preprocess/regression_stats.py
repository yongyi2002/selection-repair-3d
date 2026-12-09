"""Descriptive prompt differences; cross-environment comparisons never gate."""
import numpy as np

def difference_stats(reference, candidate, gt, mask=None):
    diff=np.abs(np.asarray(reference,dtype=np.float64)-np.asarray(candidate,dtype=np.float64))
    values=diff.ravel() if mask is None else diff[np.broadcast_to(mask,diff.shape)]
    def iou(x):
        return ((x>.5)&gt).sum(1)/np.maximum(((x>.5)|gt).sum(1),1)
    return {'max_probability_delta':float(values.max()) if len(values) else None,
            'mean_probability_delta':float(values.mean()) if len(values) else None,
            'p99_probability_delta':float(np.quantile(values,.99)) if len(values) else None,
            'fraction_delta_gt_0_1':float((values>.1).mean()) if len(values) else None,
            'point_target_entries':int(len(values)),
            'per_target_iou_delta':np.abs(iou(reference)-iou(candidate)).tolist()}

def regression_pass(stats, mode, probability_atol, iou_atol):
    if mode=='descriptive':return None
    return stats['max_probability_delta']<=probability_atol and all(x<=iou_atol for x in stats['per_target_iou_delta'])
