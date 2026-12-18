// Type 24 USB mirror decoder, independent of motion commands.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
fn crc(data: &[u8]) -> u16 {
    let mut value = 0xffffu16;
    for b in data {
        value ^= (*b as u16) << 8;
        for _ in 0..8 {
            value = (value << 1) ^ if value & 0x8000 != 0 { 0x1021 } else { 0 };
        }
    }
    value
}

/// # Safety
/// Input points to 24 bytes and out to four aligned writable doubles.
#[no_mangle]
pub unsafe extern "C" fn mirror_decode(input: *const u8, out: *mut f64) -> u8 {
    if input.is_null() || out.is_null() {
        return 0;
    }
    let p = std::slice::from_raw_parts(input, 24);
    let axis = p[11];
    if p[..2] != [0xb6, 1]
        || !(1..=7).contains(&axis)
        || p[10..14] != [255, axis, 0, 24]
        || crc(&p[..22]) != u16::from_le_bytes([p[22], p[23]])
    {
        return 0;
    }
    let raw = |i: usize| u16::from_be_bytes([p[i], p[i + 1]]) as f64;
    let signed = |i| raw(i) * 2.0 / 65535.0 - 1.0;
    let (v, t) = if axis <= 3 { (50., 36.) } else { (33., 14.) };
    let values = [
        signed(14) * 4. * std::f64::consts::PI,
        signed(16) * v,
        signed(18) * t,
        raw(20) * 0.1,
    ];
    std::ptr::copy_nonoverlapping(values.as_ptr(), out, 4);
    axis
}

#[test]
fn reject_damage_and_wrong_mode() {
    let mut p = [0u8; 24];
    p[..2].copy_from_slice(&[182, 1]);
    p[10..14].copy_from_slice(&[255, 6, 0, 24]);
    p[20..22].copy_from_slice(&[1, 4]);
    let mut out = [0.; 4];
    for mode in [0, 128] {
        p[12] = mode;
        let sum = crc(&p[..22]);
        p[22..].copy_from_slice(&sum.to_le_bytes());
        let axis = unsafe { mirror_decode(p.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(axis, if mode == 0 { 6 } else { 0 });
        assert_eq!(out[3], 26.);
        p[3] ^= 1;
        assert_eq!(unsafe { mirror_decode(p.as_ptr(), out.as_mut_ptr()) }, 0);
    }
}
