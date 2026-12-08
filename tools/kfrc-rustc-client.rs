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
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{self, Command};

fn absolutize(cwd: &Path, p: &str) -> String {
    let path = Path::new(p);
    if path.is_absolute() || p.is_empty() {
        p.to_owned()
    } else {
        cwd.join(path).to_string_lossy().into_owned()
    }
}

/// Rewrite all cwd-relative paths in rustc CLI arguments to absolute paths so
/// concurrent `kfrc-server` workers never need process-global `chdir`.
fn absolutize_args(cwd: &Path, args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if (a == "--out-dir" || a == "-o") && i + 1 < args.len() {
            out.push(a.clone());
            out.push(absolutize(cwd, &args[i + 1]));
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("--out-dir=") {
            out.push(format!("--out-dir={}", absolutize(cwd, rest)));
            i += 1;
            continue;
        }
        if a == "-L" && i + 1 < args.len() {
            out.push(a.clone());
            let next = &args[i + 1];
            if let Some((kind, path)) = next.split_once('=') {
                out.push(format!("{kind}={}", absolutize(cwd, path)));
            } else {
                out.push(absolutize(cwd, next));
            }
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("-L") {
            if !rest.is_empty() {
                if let Some((kind, path)) = rest.split_once('=') {
                    out.push(format!("-L{kind}={}", absolutize(cwd, path)));
                } else {
                    out.push(format!("-L{}", absolutize(cwd, rest)));
                }
                i += 1;
                continue;
            }
        }
        if a == "--extern" && i + 1 < args.len() {
            out.push(a.clone());
            let next = &args[i + 1];
            if let Some((name, path)) = next.split_once('=') {
                out.push(format!("{name}={}", absolutize(cwd, path)));
            } else {
                out.push(next.clone());
            }
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("--extern=") {
            if let Some((name, path)) = rest.split_once('=') {
                out.push(format!("--extern={name}={}", absolutize(cwd, path)));
            } else {
                out.push(a.clone());
            }
            i += 1;
            continue;
        }
        if let Some(rest) = a.strip_prefix('@') {
            out.push(format!("@{}", absolutize(cwd, rest)));
            i += 1;
            continue;
        }
        // Positional `.rs` input file (not a flag)
        if !a.starts_with('-') && a.ends_with(".rs") {
            out.push(absolutize(cwd, a));
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: kfrc-rustc-client <rustc> [args...]");
        process::exit(1);
    }

    let rustc_bin = &args[1];
    let rustc_args = &args[2..];

    // Fall back to direct exec for metadata-only probe invocations (`-vV`, `--print`, `--help`)
    // or stdin probes (`-`).
    let is_probe = rustc_args.iter().any(|a| {
        a == "-vV"
            || a == "--version"
            || a == "-V"
            || a == "--help"
            || a == "-"
            || a.starts_with("--print")
    });

    if !is_probe {
        if let Ok(sock) = env::var("KFRC_SERVER_SOCK") {
            if let Ok(mut stream) = UnixStream::connect(&sock) {
                let cwd_path = env::current_dir().unwrap_or_default();
                let cwd = cwd_path.to_string_lossy().into_owned();
                let abs_args = absolutize_args(&cwd_path, rustc_args);

                let mut req_args = Vec::with_capacity(abs_args.len() + 2);
                req_args.push("__KFRC_STREAM__".to_owned());
                req_args.push(rustc_bin.clone());
                req_args.extend(abs_args);

                // Forward Cargo-specific environment variables that affect `env!()` / `option_env!()`.
                let mut fwd_env: Vec<(String, String)> = Vec::new();
                for (k, v) in env::vars() {
                    if k.starts_with("CARGO")
                        || k.starts_with("KFRC_")
                        || k.starts_with("DEP_")
                        || matches!(
                            k.as_str(),
                            "OUT_DIR" | "TARGET" | "HOST" | "OPT_LEVEL" | "PROFILE" | "DEBUG" | "NUM_JOBS"
                        )
                    {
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
                    let mut stderr = io::stderr().lock();
                    let mut buf = Vec::new();
                    loop {
                        let mut hdr = [0u8; 5];
                        if stream.read_exact(&mut hdr).is_err() {
                            process::exit(1);
                        }
                        let tag = hdr[0];
                        let val = i32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]);
                        if tag == 0 {
                            let _ = stderr.flush();
                            process::exit(val);
                        } else if tag == 1 {
                            let len = val as usize;
                            buf.resize(len, 0);
                            if stream.read_exact(&mut buf).is_err() {
                                process::exit(1);
                            }
                            let _ = stderr.write_all(&buf);
                            let _ = stderr.flush();
                        } else {
                            process::exit(1);
                        }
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
