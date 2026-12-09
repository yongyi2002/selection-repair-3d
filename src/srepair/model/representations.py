"""Visible-point prompt representations; use before any neighborhood statistics."""
import numpy as np
from scipy.stats import rankdata


def raw(prompt, prompt_vis):
    return np.where(np.asarray(prompt_vis, dtype=bool), prompt, 0)


def binarize(prompt, prompt_vis, threshold):
    """Threshold must be fixed a priori or selected on seen validation only."""
    return raw(np.asarray(prompt) >= threshold, prompt_vis).astype(np.float64)


def rank_normalize(prompt, prompt_vis):
    """Average ties / visible count; invisible=0, visible zeros ranked normally."""
    p = np.asarray(prompt)
    vis = np.asarray(prompt_vis, dtype=bool)
    if p.ndim != 1 or p.shape != vis.shape:
        raise ValueError('Expected matching one-dimensional point arrays')
    result = np.zeros(p.shape, dtype=np.float64)
    if vis.any():
        result[vis] = rankdata(p[vis], method='average') / vis.sum()
    return result


def transform(prompt, name):
    """Float64 transforms, preserving endpoints without clipping for temperature."""
    p = np.asarray(prompt, dtype=np.float64)
    if name == 'identity': return p.copy()
    if name == 'center_0.8': return .5 + .8*(p-.5)
    if name == 'scale_0.8': return .8*p
    if name.startswith('power_'): return p**float(name.split('_')[1])
    if name.startswith('temperature_'):
        t = float(name.split('_')[1])
        a, b = p**(1/t), (1-p)**(1/t)
        return a/(a+b)
    raise ValueError(name)


def random_monotone_augment(prompt, prompt_vis, rng):
    """One globally monotone transform per prompt, sampled independently of batches."""
    p = np.asarray(prompt, dtype=np.float64)
    family = int(rng.integers(3))
    if family == 0:
        q = p**float(np.exp(rng.uniform(np.log(.5), np.log(2))))
    elif family == 1:
        t = float(np.exp(rng.uniform(np.log(.5), np.log(2))))
        a,b=p**(1/t),(1-p)**(1/t)
        q=a/(a+b)
    else:
        slope=float(rng.uniform(.5,1));offset=float(rng.uniform(0,1-slope))
        q=offset+slope*p
    return raw(q, prompt_vis)
