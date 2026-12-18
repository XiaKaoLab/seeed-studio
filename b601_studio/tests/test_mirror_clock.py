# Test asynchronous encoder scheduling and timestamp rollover.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import pytest
from b601_studio.backend.mirror_clock import MirrorClock, MASK


def feed(clock: MirrorClock, initial: int, cycles: int) -> None:
    for i in range(cycles):
        for axis in range(1, 8):
            t = i * 10000 + (axis - 1) * 1200 + axis * i
            clock.push(axis, (initial+t) & MASK, t / 1e6)


def test_drift_and_wrap() -> None:
    c = MirrorClock()
    feed(c, MASK-5000, 50)
    assert c.pose is not None
    assert c.pose[:6] == pytest.approx([c.target_us / 1e6]*6)
    assert 7200 <= c.span_us < 8000 and c.resets == 0
    assert c.cycles == 49


def test_no_stale_pose_or_extrapolation() -> None:
    c = MirrorClock()
    feed(c, 0, 1)
    assert c.pose is None
    c.push(1, 30000, .03)
    assert c.pose is None and c.resets == 1
    c.push(2, 29000, .029)
    assert c.pose is None and c.resets == 2


def test_encoder_jump_invalidates_group() -> None:
    c = MirrorClock()
    feed(c, 0, 3)
    assert c.pose is not None
    c.push(1, 30000, 6.)
    assert c.pose is None


def test_publish_refresh_uses_latest_common_tick() -> None:
    c = MirrorClock()
    feed(c, MASK - 9000, 2)
    deadline = c.next_us
    for axis in range(1, 5):
        t = 20000 + (axis - 1) * 1200
        c.push(axis, (MASK - 9000 + t) & MASK, t / 1e6)
    old = c.target_us
    assert c.refresh()
    assert c.target_us == 14805 > old
    assert c.span_us == 8795
    assert c.pose is not None
    assert c.pose[:6] == pytest.approx([.014805] * 6)
    assert not c.refresh()
    assert c.next_us == deadline and c.cycles == 1
    c.reset()
    assert not c.refresh() and c.pose is None

