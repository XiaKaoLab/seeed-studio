# Bounded hardware CAN transport with strict RX data-frame validation.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Universal Hardware CAN Transport for B601-RS (Windows & Linux).

Supports seamless switching from VirtualRobstrideBus to physical hardware via python-can:
  - Linux SocketCAN (interface='socketcan', channel='can0')
  - Windows / Linux PEAK PCAN-USB (interface='pcan', channel='PCAN_USBBUS1')
  - CandleLight / gs_usb USB-CAN (interface='gs_usb', channel=0)
  - Serial SLCAN / USB-to-CAN (interface='slcan', channel='COM3' or '/dev/ttyACM0')
  - Canalyst-II / ZLG / Kvaser / IXXAT
"""

from __future__ import annotations

import math
import platform
import time
from typing import Any

from ..config import B601_RS_JOINTS, CAN_BITRATE, CAN_TX_TIMEOUT_S
from ..protocol.robstride import CanFrame, CommunicationType
from .base import CanTransport


def detect_hardware_interfaces() -> dict[str, Any]:
    """Probe whether python-can is installed and list detected hardware CAN adapters."""
    info: dict[str, Any] = {
        "os": platform.system(),
        "python_can_installed": False,
        "supported_interfaces": [
            {"id": "virtual", "label": "Virtual CAN (内置物理仿真)", "example_channel": "vcan0"},
            {"id": "socketcan", "label": "Linux SocketCAN", "example_channel": "can0"},
            {"id": "pcan", "label": "PEAK PCAN-USB", "example_channel": "PCAN_USBBUS1"},
            {"id": "gs_usb", "label": "CandleLight / gs_usb", "example_channel": "0"},
            {"id": "slcan", "label": "Serial SLCAN (COM / ttyACM)", "example_channel": "COM3"},
            {"id": "canalystii", "label": "创芯科技 Canalyst-II", "example_channel": "0"},
            {"id": "t2can", "label": "T-2CAN BRIDGE1 (USB 串口桥)", "example_channel": "COM10"},
        ],
        "detected": [],
    }
    try:
        from .t2can_bridge import t2can_ports

        info["detected"].extend(
            {"interface": "t2can", "channel": port} for port in t2can_ports()
        )
    except Exception as exc:
        info["probe_note"] = str(exc)
    try:
        import can  # type: ignore

        info["python_can_installed"] = True
        try:
            configs = can.detect_available_configs(
                interfaces=["socketcan", "pcan", "gs_usb", "slcan", "kvaser", "ixxat"]
            )
            info["detected"].extend(
                {"interface": c.get("interface"), "channel": str(c.get("channel"))}
                for c in configs
            )
        except Exception as exc:
            info["probe_note"] = str(exc)
    except ImportError:
        info["probe_note"] = (
            "未安装 python-can。接入真机时执行: pip install python-can "
            "(Windows gs_usb 还需 pyusb/libusb)"
        )
    return info


class HardwareCanBus(CanTransport):
    """Real CAN 2.0B adapter backend powered by python-can."""

    def __init__(
        self,
        interface: str = "socketcan",
        channel: str = "can0",
        bitrate: int = CAN_BITRATE,
    ) -> None:
        model_by_id = {j.can_id: j.motor_model for j in B601_RS_JOINTS}
        super().__init__(model_by_id=model_by_id, history_size=500)
        self.interface = interface
        self.channel = channel
        self.bitrate = bitrate
        self._bus: Any = None

    @property
    def backend_name(self) -> str:
        return f"{self.interface}:{self.channel} @ {self.bitrate // 1000}kbps"

    @property
    def is_connected(self) -> bool:
        return self._bus is not None

    def connect(self) -> None:
        if self._bus is not None:
            return
        try:
            import can  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "连接真机 CAN 需要安装 python-can: pip install python-can"
            ) from exc

        if self.interface == "t2can":
            from .t2can_bridge import T2CanBridge

            self._bus = T2CanBridge(self.channel, bitrate=self.bitrate)
            return

        ch: Any = self.channel
        if self.interface in ("gs_usb", "canalystii") and str(ch).isdigit():
            ch = int(ch)

        self._bus = can.interface.Bus(
            interface=self.interface,
            channel=ch,
            bitrate=self.bitrate,
        )

    def disconnect(self) -> None:
        if self._bus is not None:
            try:
                self._bus.shutdown()
            finally:
                self._bus = None

    def send(self, frame: CanFrame, periodic: bool = False) -> None:
        if self._bus is None:
            raise RuntimeError("HardwareCanBus is not connected")
        import can  # type: ignore

        msg = can.Message(
            arbitration_id=frame.arbitration_id,
            is_extended_id=frame.is_extended_id,
            data=frame.data,
        )
        frame.direction = "TX"
        frame.timestamp = time.time()
        try:
            self._bus.send(msg, timeout=CAN_TX_TIMEOUT_S)
            self.record_frame(frame, periodic=periodic)
        except Exception:
            self.error_count += 1
            raise

    def recv(self, timeout: float = 0.02, periodic: bool = False) -> CanFrame | None:
        if self._bus is None:
            return None
        msg = self._bus.recv(timeout=timeout)
        if msg is None:
            return None
        # Never turn TX echoes, CAN-FD, RTR, driver errors or frames of
        # unknown age into an apparent fresh RobStride status.
        if (not msg.is_extended_id or not msg.is_rx or msg.is_remote_frame
                or msg.is_error_frame or msg.is_fd or msg.dlc != len(msg.data)
                or not 0 <= msg.arbitration_id < (1 << 29) or msg.dlc > 8):
            self.error_count += 1
            return None
        timestamp = msg.timestamp
        if not timestamp or not math.isfinite(timestamp) or timestamp < 0:
            self.error_count += 1
            if msg.arbitration_id >> 24 != CommunicationType.FAULT_REPORT:
                return None
            # Local reception time for an undated fault. A fault can only trip
            # the interlock, never establish fresh position or RESET evidence.
            timestamp = time.time()
        frame = CanFrame(
            arbitration_id=msg.arbitration_id,
            data=bytes(msg.data),
            is_extended_id=True,
            timestamp=timestamp,
            direction="RX",
        )
        self.record_frame(frame, periodic=periodic)
        return frame
