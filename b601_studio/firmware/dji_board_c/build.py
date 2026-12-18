# Build the RM C board diagnostic image with an external STM32CubeF4 CDC project.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "logs" / "cboard"


def verify() -> None:
    image = (OUT / "bridge.bin").read_bytes()
    table = struct.unpack_from("<98I", image)
    rows = subprocess.check_output(["arm-none-eabi-nm", "--defined-only", "bridge.elf"],
                                   cwd=OUT, text=True).splitlines()
    symbols = {name: int(addr, 16) for addr, _, name in
               (row.split() for row in rows if len(row.split()) == 3)}
    if table[0] != 0x20020000 or symbols["vectors"] != 0x08000000:
        raise ValueError("Wrong F407IG stack or vector base")
    for slot, name in [(1, "Reset_Handler"), (15, "tick"), (83, "usb_irq")]:
        if table[slot] != (symbols[name] | 1):
            raise ValueError(f"Bad Thumb vector for {name}")
    if any(not (v & 1 and 0x08000000 <= v < 0x08000000 + len(image)) for v in table[1:]):
        raise ValueError("Vector outside Flash")
    print(f"Image verified: {len(image)} bytes, SHA256 {hashlib.sha256(image).hexdigest()}")


def build(cube: Path, passive: bool = False) -> None:
    hal = cube / "Drivers/STM32F4xx_HAL_Driver"
    cmsis = cube / "Drivers/CMSIS"
    usb = cube / "Middlewares/ST/STM32_USB_Device_Library"
    inc = [ROOT, cube / "Inc", hal / "Inc", cmsis / "Include",
           cmsis / "Device/ST/STM32F4xx/Include", usb / "Core/Inc", usb / "Class/CDC/Inc"]
    sources = [ROOT / "board.c", ROOT / "bridge.c"]
    sources += [cube / "Src" / f"{name}.c" for name in
                ("usb_device", "usbd_desc", "usbd_conf", "system_stm32f4xx")]
    sources += [hal / "Src" / f"stm32f4xx_{name}.c" for name in
                ("hal", "hal_cortex", "hal_rcc", "hal_rcc_ex", "hal_gpio", "hal_pcd",
                 "hal_pcd_ex", "ll_usb", "hal_pwr", "hal_pwr_ex", "hal_can")]
    sources += [usb / "Core/Src" / f"usbd_{name}.c" for name in ("core", "ctlreq", "ioreq")]
    sources.append(usb / "Class/CDC/Src/usbd_cdc.c")
    OUT.mkdir(exist_ok=True, parents=True)
    flags = ["-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard",
             "-O2", "-g", "-std=gnu11", "-ffunction-sections", "-fdata-sections",
             "-DSTM32F407xx", "-DUSE_HAL_DRIVER", "-DHSE_VALUE=12000000U",
             *[f"-I{d}" for d in inc]]
    if passive:
        flags.append("-DPASSIVE_CAN")
    subprocess.run(["arm-none-eabi-gcc", *flags, "-Wall", "-Wextra", "-Werror",
                    "-fsyntax-only", *sources[:2]], check=True)
    subprocess.run(["arm-none-eabi-gcc", *flags, *sources, "-nostartfiles", "--specs=nosys.specs",
                    "-T", ROOT / "board.ld", "-Wl,--gc-sections,-Map=bridge.map",
                    "-o", "bridge.elf"], cwd=OUT, check=True)
    subprocess.run(["arm-none-eabi-objcopy", "-O", "binary", "bridge.elf", "bridge.bin"],
                   cwd=OUT, check=True)
    verify()
    subprocess.run(["arm-none-eabi-size", "bridge.elf"], cwd=OUT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cube", type=Path, help="Read-only STM32CubeF4 CDC project")
    parser.add_argument("--passive", action="store_true", help="SWD-only silent capture")
    args = parser.parse_args()
    if args.passive:
        OUT = OUT / "passive"
    build(args.cube.resolve(), args.passive)
