"""Fixed geometric kNN smoothing; unseen points are unknown, not negative votes."""
import numpy as np

def smooth_visible(prompt,visibility,neighbors):
    p=np.asarray(prompt);v=np.asarray(visibility,dtype=bool)
    weights=v[neighbors]
    numerator=(p[neighbors]*weights).sum(axis=1)
    denominator=weights.sum(axis=1)
    return np.divide(numerator,denominator,out=np.zeros(len(p),dtype=np.float64),where=denominator>0)
