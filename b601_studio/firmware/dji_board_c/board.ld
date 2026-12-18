/* STM32F407IG standalone flash and main SRAM layout.
 * Created on 2026-12-18
 * @author: https://github.com/Linmoqian
 */
ENTRY(Reset_Handler)
MEMORY {
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 1024K
  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}
_stack = ORIGIN(RAM) + LENGTH(RAM);
SECTIONS {
  .isr_vector : { KEEP(*(.isr_vector)) } > FLASH
  .text : { *(.text*) *(.rodata*) } > FLASH
  .ARM.exidx : { *(.ARM.exidx*) } > FLASH
  .data : {
    _data = .; *(.data*) . = ALIGN(4); _edata = .;
  } > RAM AT> FLASH
  _load = LOADADDR(.data);
  .bss (NOLOAD) : {
    _bss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .;
  } > RAM
  ASSERT(_ebss + 8192 <= _stack, "Insufficient stack")
}
