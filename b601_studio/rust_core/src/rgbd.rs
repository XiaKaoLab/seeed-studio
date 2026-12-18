// D415 fused height, HSV masks and point stream packing.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
// Build in rust_core: rustc --edition=2021 -O --crate-type cdylib src/rgbd.rs -o target/release/b601_rgbd.dll
use std::slice::{from_raw_parts as read, from_raw_parts_mut as write};
const W: usize = 848;
const H: usize = 480;
const N: usize = W * H;

/// # Safety
/// Inputs: N depths, W and H normalized rays, 4 plane coefficients, 3N HSV bytes.
/// Exclusive outputs: N heights, N labels, 3 planar masks of N bytes.
#[no_mangle]
pub unsafe extern "C" fn rgbd_masks_v1(
    z: *const f32,
    u: *const f32,
    v: *const f32,
    p: *const f64,
    hsv: *const u8,
    out: *mut f32,
    labels: *mut u8,
    masks: *mut u8,
) {
    let (z, u, v, p, hsv) = (
        read(z, N),
        read(u, W),
        read(v, H),
        read(p, 4),
        read(hsv, 3 * N),
    );
    let (out, labels, masks) = (write(out, N), write(labels, N), write(masks, 3 * N));
    let mut horizontal = [0.; W];
    for x in 0..W {
        horizontal[x] = u[x] as f64 * p[0];
    }
    for y in 0..H {
        let vertical = v[y] as f64 * p[1];
        for x in 0..W {
            let i = y * W + x;
            let d = z[i];
            let height = d * ((vertical + horizontal[x] + p[2]) as f32) + p[3] as f32;
            out[i] = height;
            let valid = (d > 160.) & (d < 1800.);
            let above = valid & (height > 10.) & (height < 165.) & (d < 1100.) & (y >= H / 3);
            labels[i] = (valid & (height.abs() < 10.)) as u8 + 2 * above as u8;
            let (h, s, b) = (hsv[3 * i], hsv[3 * i + 1], hsv[3 * i + 2]);
            masks[i] = (above & (h >= 8) & (h <= 25) & (s > 125) & (b > 90)) as u8;
            masks[N + i] = (above & ((h < 8) | (h > 167)) & (s > 65) & (b > 80)) as u8;
            masks[2 * N + i] = ((y >= H / 3)
                & ((d == 0.) | (valid & (height.abs() < 60.)))
                & (h > 45)
                & (h < 96)
                & (s > 22)
                & (s < 105)
                & (b > 105)) as u8;
        }
    }
}

/// # Safety
/// Inputs: N depths, 3N BGR bytes and N labels. Exclusive outputs:
/// 6N/stride² raster bytes and four u32 counters.
#[no_mangle]
pub unsafe extern "C" fn rgbd_pack_v1(
    z: *const f32,
    bgr: *const u8,
    labels: *const u8,
    stride: usize,
    raster: *mut u8,
    counts: *mut u32,
) {
    pack::<6>(z, bgr, labels, stride, raster, counts)
}

/// # Safety
/// Same inputs as rgbd_pack_v1. Output is 2N/stride² bytes of Z14L2.
#[no_mangle]
pub unsafe extern "C" fn rgbd_compact_v1(
    z: *const f32,
    bgr: *const u8,
    labels: *const u8,
    stride: usize,
    raster: *mut u8,
    counts: *mut u32,
) {
    pack::<2>(z, bgr, labels, stride, raster, counts)
}

unsafe fn pack<const SIZE: usize>(
    z: *const f32,
    bgr: *const u8,
    labels: *const u8,
    stride: usize,
    raster: *mut u8,
    counts: *mut u32,
) {
    if !matches!(stride, 1 | 2 | 4) {
        return;
    }
    let (z, bgr, labels) = (read(z, N), read(bgr, 3 * N), read(labels, N));
    let dst = write(raster, SIZE * N / (stride * stride));
    let mut n = 0;
    let mut c = [0u32; 4];
    for y in (0..H).step_by(stride) {
        for x in (0..W).step_by(stride) {
            let i = y * W + x;
            let valid = (z[i] > 160.) & (z[i] < 1800.);
            let d = if valid {
                z[i].round_ties_even() as u16
            } else {
                0
            };
            let l = labels[i];
            c[0] += valid as u32;
            c[2] += (valid & (l >= 2)) as u32;
            c[3] += (valid & (l == 3)) as u32;
            if SIZE == 2 {
                dst[n..n + 2].copy_from_slice(&(d | ((l as u16) << 14)).to_le_bytes());
            } else {
                dst[n..n + 6].copy_from_slice(&[
                    d as u8,
                    (d >> 8) as u8,
                    bgr[3 * i + 2],
                    bgr[3 * i + 1],
                    bgr[3 * i],
                    l,
                ]);
            }
            n += SIZE;
        }
    }
    c[1] = c[0];
    write(counts, 4).copy_from_slice(&c);
}
