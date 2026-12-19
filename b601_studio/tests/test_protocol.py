# Wire format boundaries and virtual CAN transactions.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Unit tests verifying bit-exact RobStride CAN 2.0B protocol & Virtual CAN bus."""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.bus import VirtualRobstrideBus
from b601_studio.backend.protocol.robstride import CanFrame, decode_active_report, inspect_frame
import pytest
from b601_studio.backend.protocol import (
    CommunicationType,
    FaultFlags,
    MotorMode,
    PARAMETER_TABLE,
    decode_mit_frame,
    decode_param_response,
    decode_status_frame,
    encode_disable_frame,
    encode_enable_frame,
    encode_get_device_id_frame,
    encode_mit_frame,
    encode_read_param_frame,
    encode_set_zero_frame,
    encode_status_frame,
    encode_write_param_frame,
    inspect_frame,
    pack_ext_id,
    unpack_ext_id,
)


def test_ext_id_bit_layout():
    ext_id = pack_ext_id(CommunicationType.OPERATION_CONTROL, 0x8123, 0x05)
    assert ext_id == ((1 << 24) | (0x8123 << 8) | 0x05)
    ct, extra, dev = unpack_ext_id(ext_id)
    assert (ct, extra, dev) == (1, 0x8123, 0x05)


def test_mit_frame_roundtrip_rs06_and_rs00():
    # RS-06
    tx6 = encode_mit_frame(device_id=2, model="rs-06", position=1.234, velocity=-2.5, kp=120.0, kd=4.5, torque=8.25)
    cmd6 = decode_mit_frame(tx6, "rs-06")
    assert cmd6.device_id == 2
    assert math.isclose(cmd6.position, 1.234, abs_tol=1e-3)
    assert math.isclose(cmd6.velocity, -2.5, abs_tol=2e-3)
    assert math.isclose(cmd6.kp, 120.0, abs_tol=0.15)
    assert math.isclose(cmd6.kd, 4.5, abs_tol=5e-3)
    assert math.isclose(cmd6.torque, 8.25, abs_tol=5e-3)

    # RS-00
    tx0 = encode_mit_frame(device_id=5, model="rs-00", position=-0.75, velocity=3.0, kp=40.0, kd=1.2, torque=-2.1)
    cmd0 = decode_mit_frame(tx0, "rs-00")
    assert cmd0.device_id == 5
    assert math.isclose(cmd0.position, -0.75, abs_tol=1e-3)
    assert math.isclose(cmd0.torque, -2.1, abs_tol=2e-3)


def test_status_frame_roundtrip_with_faults():
    faults = FaultFlags(overtemperature=True, stall=True)
    frame = encode_status_frame(
        host_id=0xFD,
        device_id=3,
        model="rs-06",
        position=1.57,
        velocity=0.42,
        torque=-4.8,
        temperature=47.3,
        mode=MotorMode.RUN,
        faults=faults,
    )
    st = decode_status_frame(frame, "rs-06")
    assert st.device_id == 3
    assert st.host_id == 0xFD
    assert st.mode == MotorMode.RUN
    assert st.faults.overtemperature is True
    assert st.faults.stall is True
    assert st.faults.undervoltage is False
    assert math.isclose(st.position, 1.57, abs_tol=1e-3)
    assert math.isclose(st.torque, -4.8, abs_tol=5e-3)
    assert math.isclose(st.temperature, 47.3, abs_tol=0.11)


def test_virtual_bus_protocol_transactions():
    bus = VirtualRobstrideBus()
    bus.connect()

    # 1. Ping ID 1
    bus.send(encode_get_device_id_frame(0xFD, 1))
    rx = bus.recv()
    assert rx is not None
    assert rx.data == bytes([0xB6, 0x01, 0x52, 0x53, 0x00, 0x00, 0x00, 0x01])

    # 2. Enable ID 1
    bus.send(encode_enable_frame(0xFD, 1))
    rx = bus.recv()
    st = decode_status_frame(rx, "rs-06")
    assert st.mode == MotorMode.RUN

    # 3. Read VBUS parameter
    bus.send(encode_read_param_frame(0xFD, 1, PARAMETER_TABLE["VBUS"]))
    rx = bus.recv()
    pid, pname, val = decode_param_response(rx)
    assert pid == 0x701C and pname == "VBUS"
    assert 45.0 < val < 50.0

    # 4. Write limit_torque parameter and read back
    bus.send(encode_write_param_frame(0xFD, 1, PARAMETER_TABLE["limit_torque"], 25.0))
    _ = bus.recv()
    bus.send(encode_read_param_frame(0xFD, 1, PARAMETER_TABLE["limit_torque"]))
    rx = bus.recv()
    _, _, val2 = decode_param_response(rx)
    assert math.isclose(val2, 25.0, abs_tol=1e-3)

    # 5. Set zero position
    bus.send(encode_set_zero_frame(0xFD, 1))
    rx = bus.recv()
    st_zero = decode_status_frame(rx, "rs-06")
    assert abs(st_zero.position) < 1e-3

    # 6. Fault injection + clear via disable(clear_fault=True)
    bus.inject_fault(2, "overtemperature")
    bus.send(encode_disable_frame(0xFD, 2, clear_fault=True))
    rx = bus.recv()
    st2 = decode_status_frame(rx, "rs-06")
    assert not st2.faults.has_fault

    # 7. Frame inspector produces clean metadata
    info = inspect_frame(rx, {2: "rs-06"})
    assert info["comm_type"] == CommunicationType.OPERATION_STATUS
    assert "ID2" in info["summary"]


def test_wire_saturation_and_all_status_bits() -> None:
    from b601_studio.backend.protocol.robstride import MODEL_LIMITS

    for model, lim in MODEL_LIMITS.items():
        for scale, signed, gain in [(-2, 0, 0), (-1, 0, 0), (0, 32767, 0),
                                    (1, 65534, 65535), (2, 65534, 65535)]:
            tx = encode_mit_frame(7, model, scale * lim.position, scale * lim.velocity,
                                  scale * lim.kp, scale * lim.kd, scale * lim.torque)
            assert tx.arbitration_id == (1 << 24) | (signed << 8) | 7
            assert tx.data == struct.pack(">HHHH", signed, signed, gain, gain)
    for mode in range(4):
        for bits in range(64):
            flags = FaultFlags.from_extra_data(bits << 8)
            rx = encode_status_frame(253, 3, "rs-06", 0, 0, 0, 32, MotorMode.RUN, flags)
            rx.arbitration_id = (2 << 24) | (mode << 22) | (bits << 16) | (3 << 8) | 253
            if mode == 3:
                with pytest.raises(ValueError, match="Reserved"):
                    decode_status_frame(rx, "rs-06")
                rx.arbitration_id = (24 << 24) | (mode << 22) | (bits << 16) | (3 << 8) | 253
                with pytest.raises(ValueError, match="Reserved"):
                    decode_active_report(rx, "rs-06")
                continue
            status = decode_status_frame(rx, "rs-06")
            assert status.mode == mode
            assert status.faults.to_bits() == bits
            status.faults.stall = not status.faults.stall
            assert decode_status_frame(rx, "rs-06").faults.to_bits() == bits


def test_virtual_motor_applies_the_decoded_mit_payload() -> None:
    from b601_studio.backend.config import B601_RS_JOINTS

    bus = VirtualRobstrideBus()
    bus.connect()
    try:
        for axis in B601_RS_JOINTS:
            tx = encode_mit_frame(axis.can_id, axis.motor_model, -0.3, 0.75, 21.0, 0.4, -1.5)
            expected = decode_mit_frame(tx, axis.motor_model)
            bus.send(tx)
            motor = bus.motors[axis.can_id]
            assert (motor.target_pos, motor.target_vel, motor.kp, motor.kd, motor.tau_ff) == (
                expected.position, expected.velocity, expected.kp, expected.kd, expected.torque
            )
            reply = bus.recv()
            assert reply is not None
            assert decode_status_frame(reply, axis.motor_model).device_id == axis.can_id
    finally:
        bus.disconnect()


def test_active_report_capture() -> None:
    frame = CanFrame(0x180006FF, bytes.fromhex("9e15803d7fff0104"), direction="RX")
    status = decode_active_report(frame, "rs-00")
    assert status.device_id == 6 and status.host_id == 255
    # Type 24 encodes 0x9e15 over [-720, 720] degrees, independent of Type 17.
    assert math.degrees(status.position) == pytest.approx(169.224994, abs=1e-6)
    assert status.temperature == 26 and abs(status.torque) < 0.001
    assert inspect_frame(frame)["decoded"]["dq_rad_s"] == round(status.velocity, 3)
    with pytest.raises(ValueError):
        decode_active_report(CanFrame(frame.arbitration_id, frame.data), "rs-00")


def test_active_report_scales() -> None:
    frame = CanFrame(0x180001FF, bytes.fromhex("0000ffff000000fa"), direction="RX")
    for model, velocity, torque in (("rs-06", 50, -36), ("rs-00", 33, -14)):
        st = decode_active_report(frame, model)
        assert (st.position, st.velocity, st.torque) == (-4 * math.pi, velocity, torque)
