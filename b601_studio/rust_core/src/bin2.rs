// Read-only PCFB BIN2 transport and bounded seven-axis native observation.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
use crate::multibody::Arm18;
use pyo3::prelude::*;
use serialport::SerialPort;
use std::io::{Error, ErrorKind, Read, Result, Write};
use std::time::{Duration, Instant};

const MAX_GAP: Duration = Duration::from_millis(15);
type Observation = (u64, u32, f64, [f32; 7], u64, f64, f64, [f64; 18], [f64; 18]);

fn check_age(elapsed: Duration, gap: Option<Duration>) -> Result<()> {
    if elapsed >= MAX_GAP || gap.is_some_and(|d| d.is_zero() || d >= MAX_GAP) {
        return Err(Error::other("Stale native observation"));
    }
    Ok(())
}

fn crc(data: &[u8]) -> u16 {
    let mut c = 0xffffu16;
    for &b in data {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x1021
            } else {
                c << 1
            };
        }
    }
    c
}
fn request(kind: u8, seq: u32) -> [u8; 12] {
    let mut b = *b"BRQ2________";
    b[4] = kind + 1;
    b[5] = !b[4];
    b[6..10].copy_from_slice(&seq.to_le_bytes());
    let c = crc(&b[..10]);
    b[10..].copy_from_slice(&c.to_le_bytes());
    b
}
type Reply = (u64, u32, [u32; 7]);
fn decode(b: &[u8; 54], kind: u8, seq: u32, last: u64) -> Result<Reply> {
    if &b[..4] != b"BRS2"
        || b[4..8] != [kind, 7, 7, 0]
        || b[8..12] != seq.to_le_bytes()
        || b[52..] != crc(&b[..52]).to_le_bytes()
    {
        return Err(Error::other("Invalid BIN2 header, sequence or CRC"));
    }
    let end = u64::from_le_bytes(b[12..20].try_into().unwrap());
    let dt = u32::from_le_bytes(b[20..24].try_into().unwrap());
    if dt == 0 || end.checked_sub(dt as u64).is_none_or(|start| start < last) {
        return Err(Error::other("Stale BIN2 timestamp"));
    }
    let words =
        std::array::from_fn(|i| u32::from_le_bytes(b[24 + i * 4..28 + i * 4].try_into().unwrap()));
    if kind == 1 && words.iter().any(|&x| !f32::from_bits(x).is_finite()) {
        return Err(Error::other("Nonfinite position"));
    }
    Ok((end, dt, words))
}

// One deadline covers fragmented USB packets, intervening console output and
// timeouts. A short read never restarts the clock or resends a request.
fn read_reply(
    port: &mut (impl Read + ?Sized),
    k: u8,
    seq: u32,
    last: u64,
    start: Instant,
) -> Result<Reply> {
    let deadline = if k == 1 {
        MAX_GAP
    } else {
        Duration::from_millis(50)
    };
    let mut b = [0; 54];
    let mut used = 0;
    while start.elapsed() < deadline {
        match port.read(&mut b[used..]) {
            Ok(0) => return Err(Error::new(ErrorKind::UnexpectedEof, "USB disconnected")),
            Ok(n) => used += n,
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::Interrupted) => continue,
            Err(e) => return Err(e),
        }
        if used < b.len() {
            continue;
        }
        if &b[..4] == b"BRS2" {
            let reply = decode(&b, k, seq, last)?;
            if start.elapsed() < deadline {
                return Ok(reply);
            }
            break;
        }
        let skip = b.windows(4).position(|w| w == b"BRS2").unwrap_or(51);
        b.copy_within(skip.., 0);
        used = 54 - skip;
    }
    Err(Error::new(ErrorKind::TimedOut, "Late BIN2 reply"))
}
fn line(port: &mut dyn SerialPort, marker: &str) -> Result<()> {
    let start = Instant::now();
    let mut b = Vec::with_capacity(512);
    while start.elapsed() < Duration::from_secs(3) {
        let mut v = [0];
        match port.read(&mut v) {
            Ok(1) => (),
            Ok(_) => continue,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => continue,
            Err(e) => return Err(e),
        }
        if v[0] == 10 {
            if String::from_utf8_lossy(&b).contains(marker) {
                return Ok(());
            }
            b.clear()
        } else {
            b.push(v[0]);
            if b.len() > 2048 {
                break;
            }
        }
    }
    Err(Error::other(format!("Missing {marker}")))
}
#[pyclass(unsendable)]
pub(super) struct Bin2 {
    port: Box<dyn SerialPort>,
    seq: u32,
    last: u64,
    pending: Option<(u32, Instant)>,
    #[pyo3(get)]
    modes: [u32; 7],
    #[pyo3(get)]
    timeout_raw: [u32; 7],
    remaining: usize,
    prefetch: bool,
    started: bool,
}
impl Bin2 {
    fn observe_inner(&mut self, observer: &mut Arm18) -> PyResult<Vec<Observation>> {
        let mut rows = Vec::with_capacity(self.remaining);
        let origin = Instant::now();
        let mut previous = None;
        while self.remaining > 0 {
            let requested = Instant::now();
            let (end, dt, rtt, q) = self.sample()?;
            let received = Instant::now();
            check_age(
                received - requested,
                previous.map(|t| received.duration_since(t)),
            )?;
            let start = Instant::now();
            let (state, sd) = observer.update_batch(end, std::array::from_fn(|i| q[i] as f64))?;
            let finished = Instant::now();
            let elapsed = finished - requested;
            check_age(elapsed, None)?;
            rows.push((
                end,
                dt,
                rtt,
                q,
                (received - origin).as_nanos() as u64,
                (finished - start).as_secs_f64() * 1e6,
                elapsed.as_secs_f64() * 1e6,
                state,
                sd,
            ));
            previous = Some(received);
        }
        Ok(rows)
    }

    fn send(&mut self, k: u8) -> Result<(u32, Instant)> {
        self.seq = self.seq.wrapping_add(1).max(1);
        let now = Instant::now();
        if self.port.write(&request(k, self.seq))? != 12 {
            return Err(Error::other("Incomplete BIN2 write"));
        }
        Ok((self.seq, now))
    }
    fn receive(&mut self, k: u8, (seq, start): (u32, Instant)) -> Result<Reply> {
        let r = read_reply(&mut *self.port, k, seq, self.last, start)?;
        self.last = r.0;
        Ok(r)
    }
}
#[pymethods]
impl Bin2 {
    #[new]
    fn new(port: &str, seed: u32, count: usize, prefetch: bool, raw: u32) -> Result<Self> {
        if !(2..=200).contains(&count) || raw != 6000 {
            return Err(Error::other("Invalid capture configuration"));
        }
        let mut port = serialport::new(port, 115200)
            .timeout(Duration::from_millis(50))
            .open()
            .map_err(Error::other)?;
        line(&mut *port, "BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")?;
        port.write_all(b"B601V1\x00\xff")?;
        line(&mut *port, "PROBE axis=1 internal=1 issued=1 match=1")?;
        let mut s = Self {
            port,
            seq: seed,
            last: 0,
            pending: None,
            modes: [0; 7],
            timeout_raw: [0; 7],
            remaining: count,
            prefetch,
            started: false,
        };
        for k in [0, 2, 3] {
            let req = s.send(k)?;
            let (_, _, w) = s.receive(k, req)?;
            if k == 2 {
                s.modes = w.map(|v| v & 255);
            } else if k == 3 {
                s.timeout_raw = w;
            }
            if (k == 2 && w.iter().any(|x| x & 255 != 0)) || (k == 3 && w != [raw; 7]) {
                return Err(Error::other("Unexpected mode or timeout"));
            }
        }
        // A single stalled driver call should not consume the 50 ms handshake
        // budget during position capture. OS scheduling can still delay return.
        s.port.set_timeout(MAX_GAP / 3).map_err(Error::other)?;
        Ok(s)
    }
    fn sample(&mut self) -> Result<(u64, u32, f64, [f32; 7])> {
        let n = std::mem::take(&mut self.remaining);
        if n == 0 {
            return Err(Error::other("BIN2 closed or exhausted"));
        }
        let req = match self.pending.take() {
            Some(r) => r,
            None => self.send(1)?,
        };
        if self.prefetch && n > 1 {
            if !self.started {
                std::thread::sleep(Duration::from_millis(2));
            }
            self.pending = Some(self.send(1)?);
        }
        let last = self.last;
        let (end, dt, w) = self.receive(1, req)?;
        let rtt = req.1.elapsed().as_secs_f64() * 1e6;
        if rtt >= 15000. || (self.started && end - last >= 15000) {
            return Err(Error::other("Stale position reply"));
        }
        self.started = true;
        self.remaining = n - 1;
        Ok((end, dt, rtt, w.map(f32::from_bits)))
    }

    // Exactly one outstanding query. Convert to Python only once, after the
    // final sample. A partial window must never be resumed after an error.
    fn observe_window(
        &mut self,
        py: Python<'_>,
        observer: &mut Arm18,
        count: usize,
    ) -> PyResult<Vec<Observation>> {
        if self.started || self.prefetch || count != self.remaining || !(2..=200).contains(&count) {
            return Err(Error::other("Requires a fresh non-prefetched BIN2 session").into());
        }
        let result = py.detach(|| self.observe_inner(observer));
        self.remaining = 0;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_window_deadlines() {
        let within = MAX_GAP - Duration::from_nanos(1);
        assert!(check_age(within, None).is_ok());
        assert!(check_age(within, Some(within)).is_ok());
        assert!(check_age(MAX_GAP, None).is_err());
        assert!(check_age(within, Some(MAX_GAP)).is_err());
        assert!(check_age(within, Some(Duration::ZERO)).is_err());
    }
    #[test]
    fn fragmented_reply_has_one_deadline() {
        struct Fragments<'a>(&'a [u8], usize);
        impl Read for Fragments<'_> {
            fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
                self.1 += 1;
                if self.1 == 3 {
                    return Err(ErrorKind::TimedOut.into());
                }
                let n = buf.len().min(3);
                self.0.read(&mut buf[..n])
            }
        }
        let mut b = [0; 54];
        b[..8].copy_from_slice(b"BRS2\x01\x07\x07\x00");
        b[8] = 42;
        b[12] = 200;
        b[20] = 100;
        let sum = crc(&b[..52]);
        b[52..].copy_from_slice(&sum.to_le_bytes());
        for n in [0, 1, 51, 52, 53, 54, 108, 320] {
            let mut wire = vec![b' '; n];
            wire.extend_from_slice(&b);
            let mut port = Fragments(&wire, 0);
            let (end, dt, _) = read_reply(&mut port, 1, 42, 0, Instant::now()).unwrap();
            assert_eq!((end, dt), (200, 100));
        }
        let mut port = Fragments(&b, 0);
        let error = read_reply(&mut port, 1, 42, 0, Instant::now() - MAX_GAP).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::TimedOut);
        assert_eq!(port.1, 0);
        let mut truncated = &b[..53];
        let error = read_reply(&mut truncated, 1, 42, 0, Instant::now()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    }
    #[test]
    fn bin2_validation() {
        assert_eq!(crc(b"123456789"), 0x29b1);
        let req = request(1, 42);
        assert_eq!(&req[..10], b"BRQ2\x02\xfd*\0\0\0");
        let mut b = [0u8; 54];
        b[..8].copy_from_slice(b"BRS2\x01\x07\x07\x00");
        b[8] = 42;
        b[12] = 200;
        b[20] = 100;
        let seal = |b: &mut [u8; 54]| {
            let c = crc(&b[..52]);
            b[52..].copy_from_slice(&c.to_le_bytes());
        };
        seal(&mut b);
        assert!(decode(&b, 1, 42, 100).is_ok());
        assert!(decode(&b, 1, 42, 101).is_err());
        assert!(decode(&b, 1, 43, 0).is_err());
        for i in 0..54 {
            let mut bad = b;
            bad[i] ^= 1;
            assert!(decode(&bad, 1, 42, 0).is_err());
        }
        for i in 0..8 {
            let mut bad = b;
            bad[i] ^= 1;
            seal(&mut bad);
            assert!(decode(&bad, 1, 42, 0).is_err());
        }
        b[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
        seal(&mut b);
        assert!(decode(&b, 1, 42, 0).is_err());
    }
}
