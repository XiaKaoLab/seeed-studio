//! Standalone 500 Hz Deterministic Rust Real-Time Daemon for Seeed B601-RS.
//!
//! Runs completely decoupled from Python/GIL/GC, computing zero-allocation FK +
//! analytical gravity compensation + 7-axis SafetyGuard + 29-bit MIT CAN encoding
//! at 500 Hz and publishing atomic binary state snapshots to a shared file (`rt_shm.bin`)
//! readable by Python/FastAPI without blocking the real-time loop.
//!
//! Usage:
//!   b601_rt_daemon [--cycles 500] [--hz 500] [--shm path/to/rt_shm.bin]

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use b601_rs_core::{rs_compute_fk_and_gravity, rs_encode_mit_frame, rs_filter_mit_command};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cycles: u64 = 500;
    let mut target_hz: f64 = 500.0;
    let mut shm_path = PathBuf::from("rt_shm.bin");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cycles" if i + 1 < args.len() => {
                cycles = args[i + 1].parse().unwrap_or(500);
                i += 2;
            }
            "--hz" if i + 1 < args.len() => {
                target_hz = args[i + 1].parse().unwrap_or(500.0);
                i += 2;
            }
            "--shm" if i + 1 < args.len() => {
                shm_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let dt = 1.0 / target_hz.max(50.0);
    let period = Duration::from_secs_f64(dt);
    let mut q = [0.0, 1.05, 1.35, -0.35, 0.0, 0.0, 0.55];
    let mut step_us: Vec<f64> = Vec::with_capacity(cycles as usize);

    let mut next_deadline = Instant::now();
    let mut last_tcp = [0.0; 3];
    let mut last_tau_g = [0.0; 6];

    for seq in 1..=cycles {
        let t0 = Instant::now();

        // 1. Zero-allocation Rust FK + analytical gravity torque
        let fkg = rs_compute_fk_and_gravity(q[0], q[1], q[2], q[3], q[4], q[5], 0.0);
        last_tcp = fkg.tcp_xyz;
        last_tau_g = fkg.tau_g;

        // 2. 7-axis SafetyGuard + 29-bit RobStride MIT frame encoding
        for j in 0..7 {
            let is_rs06 = if j < 3 { 1u8 } else { 0u8 };
            let is_grip = if j == 6 { 1u8 } else { 0u8 };
            let eff = if j < 3 { 36.0 } else if j < 6 { 14.0 } else { 3.5 };
            let safe = rs_filter_mit_command(
                is_rs06, is_grip, 0, -2.8, 3.14, eff, q[j], q[j], 0.0, 45.0, 2.5,
                if j < 6 { fkg.tau_g[j] } else { 0.0 }, dt,
            );
            q[j] = safe.q_cmd;
            let _frame = rs_encode_mit_frame(
                (j + 1) as u8, is_rs06, safe.q_cmd, safe.dq_cmd, safe.kp, safe.kd, safe.tau_ff,
            );
        }

        step_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);

        // Publish compact binary snapshot every 10 ticks (50 Hz) to shared file
        if seq % 10 == 0 || seq == cycles {
            if let Ok(mut f) = OpenOptions::new().create(true).write(true).truncate(true).open(&shm_path) {
                let mut buf = Vec::with_capacity(96);
                buf.extend_from_slice(&seq.to_le_bytes());
                buf.extend_from_slice(&target_hz.to_le_bytes());
                for v in &last_tcp {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for v in &last_tau_g {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                let _ = f.write_all(&buf);
            }
        }

        next_deadline += period;
        let now = Instant::now();
        if next_deadline > now {
            let rem = next_deadline - now;
            if rem > Duration::from_micros(900) {
                std::thread::sleep(rem - Duration::from_micros(600));
            }
            while Instant::now() < next_deadline {
                std::hint::spin_loop();
            }
        }
    }

    step_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let avg = step_us.iter().sum::<f64>() / (step_us.len().max(1) as f64);
    let p99 = step_us[((step_us.len() as f64 * 0.99).ceil() as usize).min(step_us.len() - 1)];
    println!(
        "{{\"cycles\":{},\"target_hz\":{:.1},\"avg_step_us\":{:.3},\"p99_step_us\":{:.3},\"tcp_xyz\":[{:.4},{:.4},{:.4}]}}",
        cycles, target_hz, avg, p99, last_tcp[0], last_tcp[1], last_tcp[2]
    );
}
