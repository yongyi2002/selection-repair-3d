"""Seeded protocol-matched synthetic corruption; no probability outside visibility."""
import numpy as np


def simulate_prompt(target_mask,prompt_vis,rng,**noise_params):
    target = np.asarray(target_mask,bool)
    visible = np.asarray(prompt_vis,bool)
    p = np.where(target,.9,.02).astype(np.float32)
    drop = rng.random(target.shape)<noise_params.get('drop_rate',.35)
    false_positive = rng.random(target.shape)<noise_params.get('false_positive_rate',.08)
    p[target & drop] = .1
    p[~target & false_positive] = .65
    p = np.clip(p+rng.normal(0,noise_params.get('std',.025),target.shape),0,1)
    p[~visible] = 0
    return p.astype(np.float32)
