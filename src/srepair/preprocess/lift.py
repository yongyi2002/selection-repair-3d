"""Lift maps using pixel-center coordinates and only geometrically visible views."""
import numpy as np
from scipy.ndimage import map_coordinates
from .visibility import project


def lift_soft_prob(pixel_maps, points, cameras, per_view_vis, prompt_views, definition):
    if definition not in ('logit_mean','vote'): raise ValueError(definition)
    total = np.zeros(len(points),np.float64)
    count = np.zeros(len(points),np.int32)
    for view in prompt_views:
        xy,_,inside = project(points,cameras[view])
        visible = np.asarray(per_view_vis[view],bool) & inside
        pixel_map = np.asarray(pixel_maps[view])
        if definition == 'logit_mean':
            values = map_coordinates(pixel_map,[xy[visible,1]-.5,xy[visible,0]-.5],order=1,mode='nearest')
        else:
            ix = np.floor(xy[visible]).astype(int)
            values = pixel_map[ix[:,1],ix[:,0]]
        total[visible] += values
        count[visible] += 1
    return (total/np.maximum(count,1)).astype(np.float32)
