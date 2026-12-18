# Synthetic camera-space checks for tabletop extraction and depth holes.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import cv2
import pytest
from b601_studio.backend import rgbd_scene
from b601_studio.backend.rgbd_scene import analyze, fit_table


def test_plane_with_clutter() -> None:
    rng = np.random.default_rng(8)
    x,z = rng.uniform(-250,250,1500),rng.uniform(400,900,1500)
    y = 400-.5*z+rng.normal(0,1,1500)
    y[:400] -= 80
    result = fit_table(np.column_stack((x,y,z)))
    assert result is not None
    plane, ratio = result
    assert abs(plane[3]-400/np.sqrt(1.25)) < 2
    assert plane[1] < 0 and .70 < ratio < .76
    assert fit_table(np.zeros((300,3))) is None


def test_registered_object_and_holes() -> None:
    intr = SimpleNamespace(fx=600,fy=600,ppx=424,ppy=240)
    rgb = np.zeros((480,848,3),np.uint8)
    depth = np.tile((300/(.5+(np.arange(480)-240)/600))[:,None],(1,848)).astype(np.uint16)
    cv2.circle(rgb,(420,310),42,(0,130,255),-1)
    mask = rgb[:,:,2]>0
    depth[mask] = 415
    meta, data = analyze(rgb,depth,intr,.001,2)
    assert len(data)==424*240*6 and meta['objects'][0]['name']=='橙子'
    assert meta['objects'][0]['xyz'][2]==415
    full, raw = analyze(rgb,depth,intr,.001,1)
    assert full['objects'] == meta['objects']
    assert np.frombuffer(raw,np.uint8).reshape(480,848,6)[::2,::2].tobytes() == data
    assert meta['counts'][0] >= meta['counts'][2] >= meta['counts'][3] > 0
    depth[mask]=0
    assert not analyze(rgb,depth,intr,.001,2)[0]['objects']
    depth.fill(0)
    meta,_=analyze(rgb,depth,intr,.001,4)
    assert meta['plane'] is None and meta['points']==0


@pytest.mark.skipif(rgbd_scene._native is None, reason="D415 Rust library unavailable")
def test_native_scene_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    intr = SimpleNamespace(fx=600,fy=600,ppx=424,ppy=240)
    rgb = np.random.default_rng(601).integers(0,256,(480,848,3),dtype=np.uint8)
    z = np.tile((600/(.5+(np.arange(480)-240)/600))[:,None],(1,848)).astype(np.uint16)
    z[:1,:6] = [0,320,321,323,3599,3600]
    z[260:330,400:470] = 830
    rgb[260:330,400:470] = (0,130,255)
    for stride in (1,2,4):
        result, raster = analyze(rgb,z,intr,.0005,stride)
        with monkeypatch.context() as ctx:
            ctx.setattr(rgbd_scene,'_native',None)
            ref, data = analyze(rgb,z,intr,.0005,stride)
        compact_meta, compact_data = analyze(rgb,z,intr,.0005,stride,compact=True)
        assert compact_meta == result and compact_data == rgbd_scene.pack_z14l2(data)
        assert result.pop('kernel') == 'rust' and ref.pop('kernel') == 'numpy'
        assert result == ref and raster == data


def test_z14l2_all_depths_and_labels() -> None:
    values = [(z, label) for z in range(1801) for label in range(4)]
    raw = b''.join(bytes((z & 255, z >> 8, 10, 20, 30, label)) for z, label in values)
    packed = rgbd_scene.pack_z14l2(raw)
    assert len(packed) == len(values)*2
    assert [(lo + ((hi & 63) << 8), hi >> 6)
            for lo, hi in zip(packed[::2], packed[1::2])] == values
