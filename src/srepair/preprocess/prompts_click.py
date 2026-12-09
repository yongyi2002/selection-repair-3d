"""GT-assisted fixed positive-click protocol; GT never selects SAM outputs."""
import numpy as np
from scipy.ndimage import distance_transform_edt


def choose_views(instance_pixel_counts,v):
    counts = np.asarray(instance_pixel_counts)
    order = np.argsort(-counts,kind='stable')
    valid = order[counts[order]>0]
    if len(valid)<v: raise ValueError('Target not visible in enough views')
    return valid[:v].tolist()


def choose_clicks(instance_mask_2d,c,d,rng):
    mask = np.asarray(instance_mask_2d,bool)
    if not mask.any(): raise ValueError('Empty visible target')
    distance = distance_transform_edt(mask)
    y,x = np.unravel_index(distance.argmax(),mask.shape)
    points = [(x,y)]
    allowed = mask & (distance>=d)
    allowed[y,x] = False
    candidates = np.argwhere(allowed)
    if len(candidates)<c-1: raise ValueError('Not enough interior pixels at frozen boundary distance')
    if c>1:
        for yy,xx in candidates[rng.choice(len(candidates),c-1,replace=False)]: points.append((int(xx),int(yy)))
    return np.array(points,dtype=np.float32)
