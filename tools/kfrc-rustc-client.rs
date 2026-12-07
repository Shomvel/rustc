//! Standalone zero-dependency `RUSTC_WRAPPER` client for `rustc --kfrc-server <sock>`.
//!
//! Compile once with: `rustc -O tools/kfrc-rustc-client.rs -o kfrc-rustc-client`
//! Usage:
//!   1. Start server: `rustc --kfrc-server /tmp/kfrc-rustc.sock &`
//!   2. Run Cargo:    `KFRC_SERVER_SOCK=/tmp/kfrc-rustc.sock RUSTC_WRAPPER=./kfrc-rustc-client cargo build`
//!
//! Queries like `--version` / `--print` or fallback when the server is unreachable
//! transparently exec the real `rustc` binary.

use std::env;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::process::{self, Command};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: kfrc-rustc-client <rustc> [args...]");
        process::exit(1);
    }

    let rustc_bin = &args[1];
    let rustc_args = &args[2..];

    // Fall back to direct exec for metadata-only probe invocations (`-vV`, `--print`, `--help`).
    let is_probe = rustc_args.iter().any(|a| {
        a == "-vV" || a == "--version" || a == "-V" || a == "--help" || a.starts_with("--print")
    });

    if !is_probe {
        if let Ok(sock) = env::var("KFRC_SERVER_SOCK") {
            if let Ok(mut stream) = UnixStream::connect(&sock) {
                let cwd = env::current_dir()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();

                let mut req_args = Vec::with_capacity(rustc_args.len() + 1);
                req_args.push(rustc_bin.clone());
                req_args.extend(rustc_args.iter().cloned());

                // Forward Cargo-specific environment variables that affect `env!()` / `OUT_DIR`.
                let mut fwd_env: Vec<(String, String)> = Vec::new();
                for (k, v) in env::vars() {
                    if k.starts_with("CARGO") || k == "OUT_DIR" || k.starts_with("KFRC_") {
                        fwd_env.push((k, v));
                    }
                }

                let mut payload = Vec::new();
                push_str(&mut payload, &cwd);
                payload.extend_from_slice(&(req_args.len() as u32).to_le_bytes());
                for a in &req_args {
                    push_str(&mut payload, a);
                }
                payload.extend_from_slice(&(fwd_env.len() as u32).to_le_bytes());
                for (k, v) in &fwd_env {
                    push_str(&mut payload, k);
                    push_str(&mut payload, v);
                }

                let len_hdr = (payload.len() as u32).to_le_bytes();
                if stream.write_all(&len_hdr).is_ok()
                    && stream.write_all(&payload).is_ok()
                    && stream.flush().is_ok()
                {
                    let mut hdr = [0u8; 8];
                    if stream.read_exact(&mut hdr).is_ok() {
                        let exit_code = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
                        let msg_len =
                            u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                        let mut msg = vec![0u8; msg_len];
                        let _ = stream.read_exact(&mut msg);
                        process::exit(exit_code);
                    }
                }
            }
        }
    }

    let status = Command::new(rustc_bin)
        .args(rustc_args)
        .status()
        .unwrap_or_else(|e| {
            eprintln!("kfrc-rustc-client: failed to execute `{rustc_bin}`: {e}");
            process::exit(1);
        });
    process::exit(status.code().unwrap_or(1));
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}
