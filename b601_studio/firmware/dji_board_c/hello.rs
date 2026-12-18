// Windows USB CDC HELLO latency kernel. Only emits identity-neutral handshake packets.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#![cfg(windows)]
use std::ffi::c_void;
use std::ptr::null_mut;
use std::time::{Duration, Instant};

type Handle = *mut c_void;
#[repr(C)]
struct Overlapped {
    internal: usize,
    high: usize,
    offset: [u32; 2],
    event: Handle,
}

#[link(name = "kernel32")]
extern "system" {
    fn ReadFile(h: Handle, p: *mut u8, n: u32, done: *mut u32, ov: *mut Overlapped) -> i32;
    fn WriteFile(h: Handle, p: *const u8, n: u32, done: *mut u32, ov: *mut Overlapped) -> i32;
    fn GetOverlappedResult(h: Handle, ov: *mut Overlapped, done: *mut u32, wait: i32) -> i32;
    fn GetLastError() -> u32;
}

fn hello<const N: usize>(seq: u16, kind: u8) -> [u8; N] {
    let mut frame = [0_u8; N];
    if N == 5 {
        frame[0] = 0x30 | kind;
        frame[1..3].copy_from_slice(&seq.to_le_bytes());
    } else {
        frame[..4].copy_from_slice(&[b'B', b'C', if N == 8 { 2 } else { 1 }, kind]);
        frame[4..6].copy_from_slice(&seq.to_le_bytes());
    }
    let mut crc = 0xffff_u16;
    for &byte in &frame[..N - 2] {
        crc ^= (byte as u16) << 8;
        for _ in 0..8 {
            crc = (crc << 1) ^ if crc & 0x8000 != 0 { 0x1021 } else { 0 };
        }
    }
    frame[N - 2..].copy_from_slice(&crc.to_le_bytes());
    frame
}

fn operation(event: Handle) -> Overlapped {
    Overlapped {
        internal: 0,
        high: 0,
        offset: [0; 2],
        event,
    }
}

unsafe fn started(ok: i32) -> bool {
    const ERROR_IO_PENDING: u32 = 997;
    ok != 0 || GetLastError() == ERROR_IO_PENDING
}

unsafe fn finish(h: Handle, ov: *mut Overlapped) -> Option<usize> {
    let mut n = 0;
    (GetOverlappedResult(h, ov, &mut n, 1) != 0).then_some(n as usize)
}

unsafe fn exchange(h: Handle, rd: Handle, wr: Handle, seq: u16, mode: u32) -> bool {
    // Modes 3 and 4 use one synchronous transfer of 2 or 3 T2CAN HELLO frames.
    let frames = if matches!(mode, 3 | 4) { mode - 1 } else { 1 };
    let len = match mode {
        5 => 8,
        6 => 5,
        _ => frames * 20,
    };
    let mut tx = [0_u8; 60];
    let mut rx = [0_u8; 60];
    for (i, chunk) in tx[..len as usize].chunks_exact_mut(20).enumerate() {
        chunk.copy_from_slice(&hello::<20>(seq.wrapping_add(i as u16), 1));
    }
    if mode == 5 {
        tx[..8].copy_from_slice(&hello::<8>(seq, 1));
    }
    if mode == 6 {
        tx[..5].copy_from_slice(&hello::<5>(seq, 1));
    }
    let mut read = operation(rd);
    let mut write = operation(wr);
    let deadline = Instant::now() + Duration::from_millis(100);
    let mut pending = mode == 1;
    if pending && !started(ReadFile(h, rx.as_mut_ptr(), len, null_mut(), &raw mut read)) {
        return false;
    }
    // Both stack buffers and both OVERLAPPEDs stay live until all submitted I/O completes.
    let submitted = started(WriteFile(h, tx.as_ptr(), len, null_mut(), &raw mut write));
    if submitted && mode == 2 {
        pending = started(ReadFile(h, rx.as_mut_ptr(), len, null_mut(), &raw mut read));
    }
    if !submitted || finish(h, &raw mut write) != Some(len as usize) || (mode == 2 && !pending) {
        if pending {
            let _ = finish(h, &raw mut read);
        }
        return false;
    }
    let len = len as usize;
    let mut used = 0;
    while used < len {
        if !pending {
            if Instant::now() >= deadline {
                return false;
            }
            read = operation(rd);
            if !started(ReadFile(
                h,
                rx[used..].as_mut_ptr(),
                (len - used) as u32,
                null_mut(),
                &raw mut read,
            )) {
                return false;
            }
        }
        pending = false;
        match finish(h, &raw mut read) {
            Some(n) if n <= len - used => used += n,
            _ => return false,
        }
    }
    if mode == 5 {
        return rx[..8] == hello::<8>(seq, 0x81);
    }
    if mode == 6 {
        return rx[..5] == hello::<5>(seq, 0x81);
    }
    rx[..len]
        .chunks_exact(20)
        .enumerate()
        .all(|(i, chunk)| chunk == hello::<20>(seq.wrapping_add(i as u16), 0x81))
}

/// # Safety
/// Borrow an exclusive overlapped port with finite timeouts and two distinct
/// manual-reset events. Caller owns count writable u64s and keeps handles alive.
#[no_mangle]
pub unsafe extern "C" fn hello_series(
    h: Handle,
    rd: Handle,
    wr: Handle,
    first: u16,
    count: u32,
    mode: u32,
    ns: *mut u64,
) -> u32 {
    if h.is_null()
        || rd.is_null()
        || wr.is_null()
        || rd == wr
        || ns.is_null()
        || mode > 6
        || count > 65535
    {
        return 0;
    }
    let stride = if matches!(mode, 3 | 4) { mode - 1 } else { 1 };
    for i in 0..count {
        let start = Instant::now();
        if !exchange(h, rd, wr, first.wrapping_add((i * stride) as u16), mode) {
            return i;
        }
        ns.add(i as usize).write(start.elapsed().as_nanos() as u64);
    }
    count
}

#[test]
fn python_wire_parity() {
    for (kind, crc) in [(1, [0x62, 0x3b]), (0x81, [0x70, 0x6f])] {
        let buf = hello::<20>(0x1234, kind);
        assert_eq!(buf[..6], [66, 67, 1, kind, 52, 18]);
        assert_eq!(buf[6..18], [0; 12]);
        assert_eq!(buf[18..], crc);
    }
}
