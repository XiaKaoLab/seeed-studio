# Locked T2CAN USB vocabulary, readback and rejection of incomplete scans.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import pytest
from b601_studio.backend.t2can_verify import packet, parse_batch


def test_locked_commands() -> None:
    for n in range(8):
        data = packet(n)
        assert len(data)==8 and data[:6]==b"B601V1" and data[6]^data[7]==255
    for n in (-1,8,255):
        with pytest.raises(ValueError):
            packet(n)


def test_locked_batch() -> None:
    line = "BATCH 1 7 7 0 3100 " + "400 "*7 + "3f800000 "*7 + "110007ff197000000000803f 12 34"
    assert parse_batch(line,1)==[1.]*7
    for bad in (line[:-3], line.replace("19700000","CPU=240M"), line.replace("7 7","6 7"),line.replace("3f800000","7fc00000"),line[:-4],line.replace(" 1 "," 2 ")):
        with pytest.raises(ValueError):
            parse_batch(bad,1)


def test_timeout_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock, call
    from b601_studio.backend import t2can_verify as bridge

    port = Mock()
    ready = [6000] * 7
    assert bridge.repair_missing(port, ready) == ready
    for invalid in ([0] * 6, [0] * 6 + [300]):
        with pytest.raises(ValueError):
            bridge.repair_missing(port, invalid)
    port.write.assert_not_called()
    monkeypatch.setattr(bridge, "wait_line", Mock(return_value="BATCH "))
    monkeypatch.setattr(bridge, "parse_batch", Mock(side_effect=[[3400], ready, [3400], ready]))
    assert bridge.repair_missing(port, [6000] * 6 + [0]) == ready
    assert port.write.call_args_list == [call(packet(1)), call(b"TMO-7028-6000:"+bytes((7,248)))]
    port.reset_mock()
    with pytest.raises(RuntimeError, match="axis 1"):
        bridge.repair_missing(port, [0] * 7)
    assert port.write.call_count == 2


def test_binary_batch_integrity() -> None:
    from unittest.mock import Mock
    from b601_studio.backend.t2can_binary import BatchReader, FRAME, checksum

    reader = BatchReader(Mock())
    reader.sequence = 42
    assert checksum(b"123456789") == 0x29b1
    body = FRAME.pack(b"BRS2", 1, 7, 7, 0, 42, 9000, 3300, bytes(28), 0)[:-2]
    frame = body + checksum(body).to_bytes(2, "little")
    assert len(frame) == 54
    for i in range(len(frame)):
        with pytest.raises(ValueError):
            reader.decode(frame[:i], 1)
        with pytest.raises(ValueError):
            reader.decode(frame[:i]+bytes([frame[i]^1])+frame[i+1:], 1)
    with pytest.raises(ValueError):
        reader.decode(frame, 2)
    reader.sequence = 43
    with pytest.raises(ValueError):
        reader.decode(frame, 1)
    reader.sequence = 42
    assert reader.decode(frame, 1) == [0.0]*7
    with pytest.raises(ValueError, match="Stale"):
        reader.decode(frame, 1)


def test_reset_ack_rejections() -> None:
    from b601_studio.backend.t2can_shadow import parse_ack

    good = "J6ACK 2 8 42 60000 5010 1 1 400 14000 10000"
    assert parse_ack(good)["ack_us"] == 400
    for i, value in [(1, 5), (2, 0), (3, 6), (6, 0), (7, 0), (8, 5000), (9, 0), (10, 500001)]:
        parts = good.split()
        parts[i] = str(value)
        with pytest.raises(RuntimeError):
            parse_ack(" ".join(parts))


def test_j6_speed_capture() -> None:
    from b601_studio.backend.t2can_speed import decode
    from b601_studio.backend.t2can_binary import checksum

    def frame(body: bytes) -> bytes:
        return body + f" {checksum(body):04x}".encode()

    first = frame(b"V6 00 010000 010500 011000 7ebf7f90 3d800000 00000000")
    second = frame(b"V6 01 020000 020500 021000 7ebf8000 00000000 3a800000")
    rows = decode([first, second])
    assert rows[0]["report_rad_s"] == pytest.approx(-0.1122911421)
    assert rows[0]["mech_rad_s"] == 0.0625
    assert "diff_rad_s" not in rows[0]
    assert rows[1]["diff_rad_s"] == pytest.approx(100/1024)
    for invalid in (first, second[:-1], second.replace(b"8000", b"8001"),
                    frame(b"V6 01 020000 020500 021000 7ebf8000 7fc00000 00000000"),
                    frame(b"V6 01 020000 019500 021000 7ebf8000 00000000 00000000")):
        with pytest.raises(ValueError):
            decode([first, invalid])


def test_filter_frame_validation() -> None:
    from b601_studio.backend.t2can_speed import attach_estimates
    from b601_studio.backend.t2can_binary import checksum

    body = b"F6 00 3f800000 bf800000 125"
    frame = body + f" {checksum(body):04x}".encode()
    row: dict[str, float] = {}
    attach_estimates([row], [frame])
    assert row == dict(board_ab_rad_s=1.,board_kf_rad_s=-1.,filter_cycles=125)
    for frames in ([], [frame,frame], [frame.replace(b"125",b"120")]):
        with pytest.raises(ValueError):
            attach_estimates([{}],frames)


def test_adaptive_estimate_frame() -> None:
    from b601_studio.backend.t2can_speed import attach_estimates
    from b601_studio.backend.t2can_binary import checksum

    def pack(body: bytes) -> bytes:
        return body + f" {checksum(body):04x}".encode()

    body = b"A6 00 00000000 00000000 3f800000 40000000 1 800"
    row: dict[str, float] = {}
    attach_estimates([row], [pack(body)])
    assert row["board_adaptive_rad_s"] == 1 and row["board_nis"] == 2
    assert row["board_isolated"] == 1
    for bad in (b"7fc00000", b"bf800000"):
        with pytest.raises(ValueError):
            attach_estimates([{}], [pack(body.replace(b"40000000", bad))])


def test_imm_packet() -> None:
    from b601_studio.backend.t2can_binary import checksum
    from b601_studio.backend.t2can_speed import IMM_PACKET, decode_imm_packets

    def pack(seq: int, rest: float) -> bytes:
        body = IMM_PACKET.pack(b"I6B",seq,0,10000,500,1100,bytes(4),
                               0,0,0,0,0,0,.125,rest,.25,500,900,0)[:-2]
        return body + checksum(body).to_bytes(2,"little")
    good = pack(0,.5)
    assert len(good)==63
    row = decode_imm_packets([good])[0]
    assert row["board_p_ca"] == .25 and row["board_imm_rad_s"] == .125
    for bad in (good[:-1],good[1:]+good[:1],pack(1,.5),pack(0,.9),pack(0,float("nan"))):
        with pytest.raises(ValueError):
            decode_imm_packets([bad])


def test_phy6_torque_temperature() -> None:
    from b601_studio.backend.t2can_binary import checksum
    from b601_studio.backend.t2can_speed import IMM_PACKET, decode_imm_packets

    def frame(temp: int) -> bytes:
        body = bytearray(IMM_PACKET.pack(b"P6B",0,0,10000,500,1100,bytes(4),
                         0,0,.005,0,0,0,.009,.5,.25,500,900,0)[:-2])
        body[29:33] = bytes.fromhex("7fff")+temp.to_bytes(2,"big")
        return bytes(body)+checksum(body).to_bytes(2,"little")
    row = decode_imm_packets([frame(270)])[0]
    assert row["temp_c"]==27 and row["torque_nm"]==pytest.approx(-14/65535)
    assert row["board_physical_rad_s"]==pytest.approx(.005)
    assert "board_kf_rad_s" not in row
    with pytest.raises(ValueError):
        decode_imm_packets([frame(650)])


def test_phy6_stationary_residual() -> None:
    from b601_studio.backend.physical_replay import B601RNEA, assess

    model = B601RNEA()
    zero = [0.]*6
    tau = model.inverse_dynamics(zero,zero,zero)[5]
    rows = [dict(q_rad=0.,q_us=t,report_us=t-1000,board_physical_rad_s=0.,torque_nm=tau)
            for t in (10000,20000)]
    assert assess(model,[0.]*7,rows)[0]["residual_nm"] == pytest.approx(0.)
    rows[1]["q_us"]=25000
    with pytest.raises(ValueError):
        assess(model,[0.]*7,rows)


def test_repair_capability() -> None:
    from b601_studio.backend.t2can_verify import check_repair_banner

    suffix = "B601 VERIFY1 LOCKED 1000000 A=OK rxA=0"
    for prefix in ("TMO6000 ", "TMO6000 SYNC7 BIN2 "):
        check_repair_banner(prefix + suffix)
    for bad in ("SYNC7 BIN2 " + suffix, "TMO6000 " + suffix.replace("A=OK", "A=FAIL")):
        with pytest.raises(RuntimeError):
            check_repair_banner(bad)


def test_reset_ack_capability() -> None:
    from b601_studio.backend.t2can_shadow import check_ack_banner

    suffix = "BIN2 B601 VERIFY1 LOCKED 1000000 A=OK rxA=0"
    for prefix in ("ACK4 J6OBS ", "ACK4 TMO6000 SYNC7 "):
        check_ack_banner(prefix + suffix)
    for bad in ("TMO6000 SYNC7 " + suffix, "ACK4 TMO6000 SYNC7 " + suffix.replace("A=OK", "A=FAIL")):
        with pytest.raises(RuntimeError):
            check_ack_banner(bad)

def test_fast_stop_distinguishes_lease_from_host_stop() -> None:
    from b601_studio.backend.t2can_shadow import check_ack_banner, parse_ack

    check_ack_banner("ACK5 TMO6000 SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")
    manual = "J6ACK5 2 8 42 60000 5010 1 1 400 14000 10000 100 0 30"
    lost = "J6ACK5 5 18 78 110000 5030 1 1 500 14000 10000 200 1 50000"
    assert parse_ack(manual)["trigger_to_ack_us"] == 500
    assert parse_ack(lost, lease=True)["trigger_to_ack_us"] == 700
    for bad in (manual, lost.replace("200 1", "200 0"), lost.replace("50000", "49999"),
                lost.replace("200 1", "4500 1"), lost.replace("1 1 500", "1 0 500")):
        with pytest.raises(RuntimeError):
            parse_ack(bad, lease=True)


def test_j6_stall_requires_ack_during_pause() -> None:
    from b601_studio.backend.t2can_shadow import parse_ack

    line = "J6ACK6 5 4 18 72000 5010 1 1 410 14000 10000 300 2 15000 37000"
    assert parse_ack(line, stall=True)["last_tick_to_ack_us"] == 15710
    for bad in (line.replace("37000", "15710"), line.replace("300 2", "300 1"),
                line.replace("1 1 410", "1 0 410"), line.replace("15000", "50000")):
        with pytest.raises(RuntimeError):
            parse_ack(bad, stall=True)
    with pytest.raises(RuntimeError):
        parse_ack(line, lease=True)
