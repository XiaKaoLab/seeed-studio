// Read-only PCFB BIN2 transport with one optional queued position request.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
use pyo3::prelude::*;
use serialport::SerialPort;
use std::io::{Error, Read, Result, Write};
use std::time::{Duration, Instant};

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
    fn send(&mut self, k: u8) -> Result<(u32, Instant)> {
        self.seq = self.seq.wrapping_add(1).max(1);
        let now = Instant::now();
        if self.port.write(&request(k, self.seq))? != 12 {
            return Err(Error::other("Incomplete BIN2 write"));
        }
        Ok((self.seq, now))
    }
    fn receive(&mut self, k: u8, (seq, start): (u32, Instant)) -> Result<Reply> {
        let mut b = [0; 54];
        let mut used = 0;
        while start.elapsed() < Duration::from_millis(50) {
            self.port.read_exact(&mut b[used..])?;
            if &b[..4] == b"BRS2" {
                let r = decode(&b, k, seq, self.last)?;
                if start.elapsed() >= Duration::from_millis(50) {
                    break;
                }
                self.last = r.0;
                return Ok(r);
            }
            let skip = b.windows(4).position(|w| w == b"BRS2").unwrap_or(51);
            b.copy_within(skip.., 0);
            used = 54 - skip;
        }
        Err(Error::other("Late BIN2 reply"))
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
}

#[cfg(test)]
mod tests {
    use super::*;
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
