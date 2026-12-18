# Fit a tabletop and locate visible surface samples in D415 color coordinates (mm).
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from typing import Any
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import cv2
import numpy as np

def _load_native() -> ct.CDLL | None:
    path = Path(__file__).resolve().parents[1]/"rust_core/target/release/b601_rgbd.dll"
    try:
        dll = ct.CDLL(str(path))
        dll.rgbd_masks_v1.argtypes = [ct.c_void_p]*8
        dll.rgbd_pack_v1.argtypes = [ct.c_void_p]*3+[ct.c_size_t]+[ct.c_void_p]*2
        dll.rgbd_masks_v1.restype = dll.rgbd_pack_v1.restype = None
        if hasattr(dll, "rgbd_compact_v1"):
            dll.rgbd_compact_v1.argtypes = dll.rgbd_pack_v1.argtypes
            dll.rgbd_compact_v1.restype = None
        return dll
    except (OSError, AttributeError):
        return None


_native = _load_native()
_marker_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aruco")
_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000))


def fit_table(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """RANSAC for the fixed, downward-looking camera. Orient normal toward camera."""
    if len(points) < 200:
        return None
    rng = np.random.default_rng(601)
    p = points[rng.choice(len(points), min(len(points), 1500), replace=False)]
    a, b, c = p[rng.integers(len(p), size=(3, 96))]
    normals = np.cross(b-a, c-a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    offsets = -np.sum(normals*a, axis=1)
    ok = (np.abs(normals[:, 1]) > .50) & (np.abs(offsets) > 120)
    if not ok.any():
        return None
    normals, offsets = normals[ok], offsets[ok]
    err = np.abs(np.einsum('ij,kj->ik', p, normals) + offsets)
    best = (err < 9).sum(axis=0).argmax()
    n, d = normals[best], offsets[best]
    for tol in (10, 7):
        inliers = points[np.abs(np.einsum('ij,j->i', points, n)+d) < tol]
        if len(inliers) < .25 * len(points):
            return None
        center = inliers.mean(axis=0)
        n = np.linalg.eigh(np.cov((inliers-center).T))[1][:, 0]
        d = -float(n @ center)
        if d < 0:
            n, d = -n, -d
    if n[1] > -.5 or np.linalg.eigvalsh(np.cov(inliers.T))[1] < 900:
        return None
    return np.r_[n, d], len(inliers)/len(points)


def pack_z14l2(raster: bytes) -> bytes:
    """D415 0..1800 mm and labels 0..3, little endian, row major."""
    src = np.frombuffer(raster, np.uint8).reshape(-1, 6)
    dst = np.empty((len(src), 2), np.uint8)
    dst[:, 0] = src[:, 0]
    np.left_shift(src[:, 5], 6, out=dst[:, 1])
    dst[:, 1] |= src[:, 1]
    return dst.tobytes()


def analyze(bgr: np.ndarray, depth: np.ndarray, intr: Any, scale: float,
            stride: int, *, compact: bool = False) -> tuple[dict[str, Any], bytes]:
    h, w = depth.shape
    markers = _marker_worker.submit(_detector.detectMarkers, bgr)
    z = depth.astype(np.float32) * (scale*1000)
    u = (np.arange(w, dtype=np.float32)-intr.ppx)/intr.fx
    v = (np.arange(h, dtype=np.float32)-intr.ppy)/intr.fy
    roi = np.s_[h//3:h-12:6, w//6:5*w//6:6]
    sample = z[roi]
    points = np.stack((sample*u[roi[1]], sample*v[roi[0], None], sample), axis=-1)
    fit = fit_table(points[(points[:,:,2]>250) & (points[:,:,2]<1400)])
    native = (_native if depth.shape == (480,848) and bgr.shape == (480,848,3)
              and bgr.dtype == np.uint8 and stride in (1,2,4)
              and bgr.flags.c_contiguous and z.flags.c_contiguous and z.dtype == np.float32
              and u.dtype == v.dtype == np.float32 else None)
    if native is None:
        valid = (z>160) & (z<1800)
    objects: list[dict[str, Any]] = []
    labels = np.zeros((h,w), dtype=np.uint8)
    meta: dict[str, Any] = dict(objects=objects, stride=stride, plane=None,
        k=[intr.fx,intr.fy,intr.ppx,intr.ppy])
    if fit is not None:
        plane, ratio = fit
        if native is not None:
            hsv = cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
            height = np.empty_like(z)
            masks = np.empty((3,h,w),np.uint8)
            coefficients = np.ascontiguousarray(plane,dtype=np.float64)
            native.rgbd_masks_v1(*(arr.ctypes.data for arr in
                (z,u,v,coefficients,hsv,height,labels,masks)))
            above = labels == 2
        else:
            # Evaluate the plane along each ray without materializing a full XYZ image.
            rays = (v[:, None]*plane[1]+u*plane[0]+plane[2]).astype(np.float32)
            height = z*rays + np.float32(plane[3])
            table = (np.abs(height)<10) & valid
            labels[table] = 1
            above = valid & (height>10) & (height<165) & (z<1100)
            above[:h//3] = False
            labels[above] = 2
            hue,sat,val = cv2.split(cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV))
            colors = {
                '橙子': (hue>=8)&(hue<=25)&(sat>125)&(val>90),
                '苹果': ((hue<8)|(hue>167))&(sat>65)&(val>80),
                '浅绿勺': (hue>45)&(hue<96)&(sat>22)&(sat<105)&(val>105)
            }
        meta.update(plane=plane.tolist(), inliers=round(ratio*100,1))

        def add(name: str, mask: np.ndarray, bounds: list[int]) -> None:
            x0,y0,width,length = bounds
            crop = np.s_[y0:y0+length,x0:x0+width]
            region = (mask>0) & above[crop]
            if np.count_nonzero(region)<max(25,.15*np.count_nonzero(mask)):
                if name.startswith("ArUco") or name=="浅绿勺":
                    objects.append(dict(name=name, box=bounds, xyz=None, height=None))
                return
            yy, xx = np.nonzero(region)
            zz = z[crop][yy,xx]
            xyz = np.median(np.stack((zz*u[xx+x0], zz*v[yy+y0], zz),axis=1),axis=0)
            objects.append(dict(name=name, box=bounds, xyz=np.rint(xyz).astype(int).tolist(),
                                height=round(float(np.percentile(height[crop][region],95)))))
            labels[crop][region] = 3

        names = ('橙子', '苹果', '浅绿勺')
        for index, name in enumerate(names):
            if native is not None:
                mask = masks[index]
            else:
                color = colors[name]
                mask = (color & above).astype(np.uint8)
                if name == '浅绿勺':
                    mask = (color & ((z==0) | (valid & (abs(height)<60)))).astype(np.uint8)
                    mask[:h//3] = 0
            smooth = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
            for contour in cv2.findContours(smooth,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                x,y,bw,bh = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                if area<600 or min(bw,bh)<24 or area/(bw*bh)<.25:
                    continue
                if name=='浅绿勺':
                    rect = cv2.minAreaRect(contour)[1]
                    if max(rect)<85 or max(rect)<2*min(rect):
                        continue
                elif not (.55<bw/bh<1.9 and min(bw,bh)>37 and area/(bw*bh)>.43):
                    continue
                component = cv2.drawContours(np.zeros((bh,bw),np.uint8),[contour],0,1,-1,offset=(-x,-y))
                add(name,component & mask[y:y+bh,x:x+bw],[x,y,bw,bh])
        corners, ids, _ = markers.result()
        if ids is not None:
            for poly, marker in zip(corners, ids.flatten()):
                pts = np.rint(poly[0]).astype(np.int32)
                x,y,bw,bh = cv2.boundingRect(pts)
                mask = cv2.fillConvexPoly(np.zeros((bh,bw),np.uint8),pts-(x,y),1)
                add(f'ArUco {marker}',mask,[x,y,bw,bh])
        objects.sort(key=lambda obj: obj['box'][0])
    # Z16 (little endian mm), RGB8, label. Preserve raster order for browser deprojection.
    meta['kernel'] = 'rust' if native is not None else 'numpy'
    if native is not None:
        direct = compact and hasattr(native, "rgbd_compact_v1")
        encode = native.rgbd_compact_v1 if direct else native.rgbd_pack_v1
        packed = np.empty((h//stride,w//stride,2 if direct else 6),np.uint8)
        totals = np.empty(4,np.uint32)
        encode(z.ctypes.data,bgr.ctypes.data,labels.ctypes.data,
                            stride,packed.ctypes.data,totals.ctypes.data)
        meta.update(points=int(totals[0]), counts=totals.tolist())
        if compact and not direct:
            return meta, pack_z14l2(packed.tobytes())
        return meta,packed.tobytes()
    sl = np.s_[::stride,::stride]
    raster = np.zeros((*z[sl].shape,6),dtype=np.uint8)
    raster[:,:,:2] = np.where(valid[sl],np.rint(z[sl]),0).astype('<u2').view(np.uint8).reshape(*z[sl].shape,2)
    raster[:,:,2:5] = bgr[sl][:,:,::-1]
    raster[:,:,5] = labels[sl]
    meta['points'] = int(valid[sl].sum())
    counts = np.bincount(labels[sl][valid[sl]], minlength=4)
    meta['counts'] = [meta['points'], meta['points'], int(counts[2]+counts[3]), int(counts[3])]
    data = raster.tobytes()
    return meta, pack_z14l2(data) if compact else data
