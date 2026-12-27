# Causal bank isolation, motion accuracy and stale-input rejection.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import ctypes as ct
import math


import pytest

from b601_studio.backend.axis_replay import Sample, compile_bank


@pytest.fixture(scope="module")
def lib(tmp_path_factory: pytest.TempPathFactory) -> ct.CDLL:
    return compile_bank(tmp_path_factory.mktemp("bank"))


def test_motion(lib: ct.CDLL) -> None:
    bank = ct.create_string_buffer(lib.bank_bytes())
    single = ct.create_string_buffer(lib.bank_bytes())
    errors = []
    for tick in range(1, 501):
        t = tick / 100
        rows = (Sample * 7)(*(Sample(i, tick * 10000, .02 * math.sin(4*t+i))
                              for i in range(1, 7)), Sample(7, tick * 10000, 3.2))
        ref = Sample(6, tick * 10000, rows[5].q_rad)
        assert lib.observe(single, ct.byref(ref), 1)
        assert lib.observe(bank, rows, 7)
        assert bytes(ref) == bytes(rows[5])
        assert rows[6].v_rad_s == rows[6].a_rad_s2 == 0
        if tick > 100:
            errors.extend((r.v_rad_s - .08 * math.cos(4*t+r.axis))**2 for r in rows[:6])
    rms = math.sqrt(sum(errors)/len(errors))
    print("velocity RMS error rad/s", rms)
    assert rms < .01


@pytest.mark.parametrize("row", [Sample(1, 10000, 0), Sample(1, 25000, 0),
                                 Sample(8, 20000, 0), Sample(1, 20000, math.nan)])
def test_invalid(lib: ct.CDLL, row: Sample) -> None:
    bank = ct.create_string_buffer(lib.bank_bytes())
    assert lib.observe(bank, ct.byref(Sample(1, 10000, 0)), 1)
    assert not lib.observe(bank, ct.byref(row), 1)



def test_causal_prediction(lib: ct.CDLL) -> None:
    bank = ct.create_string_buffer(lib.bank_bytes())
    latest, out = (Sample * 7)(), (Sample * 7)()
    held = projected = 0.
    for tick in range(1, 501):
        now = tick * 10000
        for i in range(7):
            stamp = now - 1500*i
            latest[i] = Sample(i+1, stamp, .02*math.sin(4*stamp*1e-6+i))
        assert lib.observe(bank, latest, 7)
        original = bytes(latest)
        assert lib.predict7(latest, now, out)
        assert bytes(latest) == original
        for i in range(7):
            assert out[i].us == latest[i].us
            if tick > 100:
                truth = .02*math.sin(4*now*1e-6+i)
                held += (latest[i].q_rad-truth)**2
                projected += (out[i].q_rad-truth)**2
    print("held and predicted RMS rad", math.sqrt(held/2800), math.sqrt(projected/2800))
    assert projected < held
    previous = bytes(out)
    for invalid in (now-1, now+6000):
        assert not lib.predict7(latest, invalid, out)
        assert bytes(out) == previous
    latest[6].us = 0
    assert not lib.predict7(latest, now, out)
    assert bytes(out) == previous
