"""Camera-z visibility, with optional exact subpixel triangle depth."""
import numpy as np
from scipy.ndimage import map_coordinates
from numba import njit


def project(points, camera):
    R, t, K = map(np.asarray, (camera['R'], camera['t'], camera['K']))
    cp = np.asarray(points) @ R.T + t
    xy = cp[:, :2] / cp[:, 2:] * np.diag(K)[:2] + K[:2, 2]
    inside = (cp[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < camera['width']) & (xy[:, 1] >= 0) & (xy[:, 1] < camera['height'])
    return xy, cp[:, 2], inside


def per_view_visibility(points, cameras, depths, tau):
    """Baseline nearest-pixel camera-z test; depth background is zero."""
    out = []
    for camera, depth in zip(cameras, depths):
        xy, z, inside = project(points, camera)
        ix = np.floor(xy).astype(int)
        sample = np.zeros(len(points))
        sample[inside] = depth[ix[inside, 1], ix[inside, 0]]
        out.append(inside & (sample > 0) & (np.abs(z-sample) < tau))
    return np.asarray(out)


@njit(cache=True)
def _subpixel_depth(query, projected_vertices, vertex_z, faces):
    depth = np.full(len(query), np.inf)
    for ids in faces:
        a, b, c = projected_vertices[ids[0]], projected_vertices[ids[1]], projected_vertices[ids[2]]
        za, zb, zc = vertex_z[ids[0]], vertex_z[ids[1]], vertex_z[ids[2]]
        if min(za, zb, zc) <= 0: continue
        den = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den) < 1e-12: continue
        xmin, xmax = min(a[0],b[0],c[0]), max(a[0],b[0],c[0])
        ymin, ymax = min(a[1],b[1],c[1]), max(a[1],b[1],c[1])
        for i in range(len(query)):
            x,y = query[i]
            if x < xmin-1e-7 or x > xmax+1e-7 or y < ymin-1e-7 or y > ymax+1e-7: continue
            w0 = ((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den
            w1 = ((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den
            w2 = 1-w0-w1
            if min(w0,w1,w2) < -1e-8: continue
            inv = w0/za+w1/zb+w2/zc
            if inv > 0: depth[i] = min(depth[i],1/inv)
    return depth


def subpixel_visibility(points, vertices, faces, cameras, tau=1e-6):
    """Evaluate the z-buffer at each exact point projection, without GT labels.

    Unlike nearest-pixel sampling this requires the source geometry. This
    implementation refinement must be recorded in the protocol decision log.
    """
    out = []
    for camera in cameras:
        xy,z,inside = project(points,camera)
        vxy,vz,_ = project(vertices,camera)
        depth = _subpixel_depth(xy.astype(np.float64),vxy.astype(np.float64),vz.astype(np.float64),faces.astype(np.int64))
        out.append(inside & (np.abs(z-depth) < tau))
    return np.asarray(out)


def feat_vis(per_view_vis):
    return np.asarray(per_view_vis,dtype=bool).any(axis=0)


def prompt_vis(per_view_vis,prompt_views):
    if not len(prompt_views): return np.zeros(np.asarray(per_view_vis).shape[1],bool)
    return np.asarray(per_view_vis,dtype=bool)[prompt_views].any(axis=0)
