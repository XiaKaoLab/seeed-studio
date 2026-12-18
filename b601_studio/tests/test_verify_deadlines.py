# Exercise VERIFY1 dry-run firmware with a deterministic one-slot queue and clock.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest


def test_phy6_transport_gap() -> None:
    from b601_studio.backend.t2can_speed import IMM_PACKET, check_window
    packets = [b"P6B" + bytes([i]) + bytes(IMM_PACKET.size-4) for i in range(40)]
    check_window(b"VEND 40 1 400000", packets)
    with pytest.raises(RuntimeError, match="shutdown"):
        check_window(b"VEND 40 0 400000", packets)
    with pytest.raises(RuntimeError, match=r"missing=\[13\]"):
        check_window(b"VEND 40 1 400000", packets[:13]+packets[14:])
    with pytest.raises(RuntimeError, match="order"):
        check_window(b"VEND 40 1 400000", packets[::-1])


def test_verify_stop_priority_and_deadlines(tmp_path: Path) -> None:
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("Host GCC required")
    src = (Path(__file__).parents[1] / "firmware/t2can/src/mirror.c").read_text(encoding="utf8")
    start = src.rindex("typedef struct", 0, src.index("} verify_command_t;"))
    code = src[start:src.index("#endif", start)]
    test = tmp_path / "dry.c"
    exe = tmp_path / "dry.exe"
    test.write_text("""
#include <stdint.h>
#include <assert.h>
typedef struct { int channel, status, na, poll_hz; } log_item_t;
static int64_t now_us;
static int full, repeat;
#define esp_timer_get_time() now_us
#define xQueueOverwriteFromISR(q,p,t) do { slot=*(p); full=1; } while(0)
#define xQueueSendFromISR(q,p,t) do { if(!full) xQueueOverwriteFromISR(q,p,t); } while(0)
#define xQueueReceive(q,p,t) (full ? (*(p)=slot,full=0,1) : 0)
#define ulTaskNotifyTake(a,b) do { now_us+=1000; if(repeat) queue_verify(6); } while(0)
""" + code.replace("} verify_command_t;", "} verify_command_t; static verify_command_t slot;") + """
int main(void) {
    log_item_t r={0};
    queue_verify(6); queue_verify(7); queue_verify(6);
    dry_run(&r,0);
    assert(r.status==1 && r.na==0 && now_us==0);
    now_us=10000; queue_verify(6); now_us=42000;
    dry_run(&r,0);
    assert(r.status==2 && now_us==60000);
    now_us=0; repeat=1;
    dry_run(&r,0);
    assert(r.status==3 && now_us==500000);
    return 0;
}
""", encoding="ascii")
    subprocess.run([gcc, "-std=c99", str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=5)


def test_j6_shadow(tmp_path: Path) -> None:
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("Host GCC required")
    root = Path(__file__).parents[1]
    exe = tmp_path / "j6.exe"
    subprocess.run([gcc, "-std=c99", "-Wall", "-Werror", "-I", str(root / "firmware/t2can/src"),
                    str(root / "tests/j6_shadow.c"), "-lm", "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=5)


def test_velocity_replay() -> None:
    from b601_studio.backend.velocity_replay import motion, replay

    if not shutil.which("gcc"):
        pytest.skip("Host GCC required")
    first, second = motion(0), motion(2)
    replay([first,second])
    for k in ("ab_rad_s","kf_rad_s"):
        assert first[0][k] == second[0][k] == 0
        assert first[99][k] == 0
        assert first[120][k] == pytest.approx(.08,abs=.0001)
    assert first[102]["ab_rad_s"] > .072 > first[102]["kf_rad_s"]
    assert first[104]["kf_rad_s"] >= .072


def test_velocity_rejects_stale_input() -> None:
    from b601_studio.backend.velocity_replay import replay

    if not shutil.which("gcc"):
        pytest.skip("Host GCC required")
    with pytest.raises(subprocess.CalledProcessError) as error:
        replay([[dict(q_us=10000,q_rad=0.),dict(q_us=25000,q_rad=0.)]])
    assert error.value.returncode == 2


def test_adaptive_velocity() -> None:
    from b601_studio.backend.velocity_replay import motion, replay

    if not shutil.which("gcc"):
        pytest.skip("Host GCC required")
    step = motion(0)
    spike = motion(0)[:60]
    spike[40]["q_rad"] = .002
    replay([step, spike])
    assert step[101]["nis"] > 16 and step[101]["adaptive_rad_s"] == 0
    assert step[102]["adaptive_rad_s"] == pytest.approx(.08)
    assert not step[102]["isolated"]
    assert spike[41]["isolated"] and spike[40]["nis"] > 16
    assert all(r["adaptive_rad_s"] == 0 for r in spike)


def test_imm_probabilities_and_slow_start() -> None:
    from b601_studio.backend.velocity_replay import motion, replay

    if not shutil.which("gcc"):
        pytest.skip("Host GCC required")
    slow, sine = motion(0), motion(2)
    for row in slow:
        row["q_rad"] /= 16
    replay([sine,slow])
    for row in slow+sine:
        probs = [row[k] for k in ("p_static","p_cv","p_ca")]
        assert all(0 <= p <= 1 for p in probs)
        assert sum(probs) == pytest.approx(1,abs=1e-6)
    assert slow[99]["p_static"] > .9
    assert slow[104]["imm_rad_s"] >= .0045
    assert slow[120]["imm_rad_s"] == pytest.approx(.005,abs=.0005)
    assert slow[120]["p_cv"] > slow[120]["p_static"]


def test_physical_projection() -> None:
    from b601_studio.backend.velocity_replay import motion, replay

    if not shutil.which("gcc"):
        pytest.skip("Host GCC required")
    windows = [motion(0) for _ in range(4)]
    for w, speed in zip(windows, (.005,-.005,.01,-.01),strict=True):
        for r in w:
            r["q_rad"] *= speed/.08
    replay(windows)
    for w, speed in zip(windows, (.005,-.005,.01,-.01),strict=True):
        assert max(abs(r["physical_rad_s"]) for r in w) <= abs(speed)*1.10
        assert all(.90 <= r["physical_rad_s"]/speed <= 1.10 for r in w[104:])
        assert all(abs(r["physical_rad_s"])<=abs(r["imm_rad_s"])+1e-8 for r in w)
