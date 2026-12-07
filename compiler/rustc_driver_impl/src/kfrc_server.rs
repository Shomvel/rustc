//! Persistent compilation daemon (`rustc --kfrc-server <socket_path>`).
//!
//! Keeps `librustc_driver`, `libLLVM`, and the process-global read-only
//! `PersistentMetadataCache` + `InMemoryRmetaRegistry` warm in memory across
//! multi-crate workspace builds (Topics A & G), eliminating per-crate OS process
//! startup, dynamic linker relocation, and repeated `libcore`/`liballoc`/`libstd`
//! `.rlib` unpacking and metadata validation.

#[cfg(unix)]
pub(crate) fn run_server(sock_path: &str) -> ! {
    use std::io::Read;
    use std::os::unix::net::UnixListener;
    use std::path::Path;
    use std::time::Instant;

    use crate::{TimePassesCallbacks, catch_with_exit_code, run_compiler};

    // Enable process-global PersistentMetadataCache & InMemoryRmetaRegistry.
    // SAFETY: Called once at server startup before spawning worker threads.
    unsafe {
        std::env::set_var("KFRC_SERVER_ACTIVE", "1");
    }
    // KFRC-PATCH: Pre-initialize thread-safe sync mode so this persistent server can handle
    // any mix of `-Z threads=1` and `-Z threads=N` requests across its lifetime.
    rustc_data_structures::sync::set_dyn_thread_safe_mode(true);

    let path = Path::new(sock_path);
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }

    let listener = match UnixListener::bind(path) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("[kfrc-server] failed to bind `{sock_path}`: {err}");
            std::process::exit(1);
        }
    };

    eprintln!("[kfrc-server] listening on {sock_path} (persistent CStore + in-mem rmeta active)");

    for stream_res in listener.incoming() {
        let mut stream = match stream_res {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[kfrc-server] accept error: {err}");
                continue;
            }
        };

        let mut len_buf = [0u8; 4];
        if stream.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let payload_len = u32::from_le_bytes(len_buf) as usize;
        if payload_len > 16 * 1024 * 1024 {
            let _ = write_response(&mut stream, 1, "request payload too large");
            continue;
        }

        let mut payload = vec![0u8; payload_len];
        if stream.read_exact(&mut payload).is_err() {
            continue;
        }

        let Some((cwd, args, env_vars)) = decode_request(&payload) else {
            let _ = write_response(&mut stream, 1, "malformed request frame");
            continue;
        };

        // Handle shutdown control message.
        if args.len() == 1 && args[0] == "__KFRC_SHUTDOWN__" {
            rustc_interface::util::drain_kfrc_reaper();
            let _ = write_response(&mut stream, 0, "bye");
            let _ = std::fs::remove_file(path);
            std::process::exit(0);
        }

        // KFRC-PATCH: Wave 3 — Single-process concurrent `WorkspaceCtxt` batch compilation.
        // Protocol: args = ["__KFRC_WORKSPACE__", crate1_args..., "__KFRC_SEP__", crate2_args..., ...]
        // Compiles all workspace crates concurrently inside one single address space (1 thread
        // per crate across N cores, strictly thread-local `SESSION_GLOBALS`, sharing immutable
        // `std` `CrateMetadataSnapshot` + `PersistentMetadataCache` + `WorkspaceMemoryGraph`
        // + `InMemoryRmetaRegistry` + background `kfrc-gc-reaper`!).
        if args.first().map(|s| s.as_str()) == Some("__KFRC_WORKSPACE__") {
            let mut batches: Vec<Vec<String>> = Vec::new();
            let mut cur: Vec<String> = Vec::new();
            for a in args.into_iter().skip(1) {
                if a == "__KFRC_SEP__" {
                    if !cur.is_empty() {
                        batches.push(std::mem::take(&mut cur));
                    }
                } else {
                    cur.push(a);
                }
            }
            if !cur.is_empty() {
                batches.push(cur);
            }

            // KFRC-PATCH: Persistent warm workspace worker slots so each slot keeps its
            // 1T `rustc-ws-slot` Rayon pool + `sync::Registry` warm across batch requests.
            type WsTask = (Vec<String>, std::sync::mpsc::SyncSender<(i32, f64)>);
            static WS_WORKERS: std::sync::OnceLock<
                std::sync::Mutex<Vec<std::sync::mpsc::SyncSender<WsTask>>>,
            > = std::sync::OnceLock::new();
            let workers_mtx = WS_WORKERS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
            let mut workers = workers_mtx.lock().unwrap();
            while workers.len() < batches.len() {
                let slot_id = workers.len();
                let (tx, rx) = std::sync::mpsc::sync_channel::<WsTask>(1);
                let _ = std::thread::Builder::new()
                    .name(format!("kfrc-ws-{slot_id}"))
                    .spawn(move || {
                        rustc_interface::util::set_workspace_concurrent_thread(true);
                        while let Ok((crate_args, done_tx)) = rx.recv() {
                            let ct0 = Instant::now();
                            let mut callbacks = TimePassesCallbacks::default();
                            let rc = catch_with_exit_code(|| {
                                run_compiler(&crate_args, &mut callbacks)
                            });
                            let cms = ct0.elapsed().as_secs_f64() * 1000.0;
                            let _ = done_tx.send((rc, cms));
                        }
                    });
                workers.push(tx);
            }

            let t0 = Instant::now();
            let mut receivers = Vec::with_capacity(batches.len());
            for (slot_idx, crate_args) in batches.into_iter().enumerate() {
                let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
                let _ = workers[slot_idx].send((crate_args, done_tx));
                receivers.push(done_rx);
            }
            let mut results: Vec<(i32, f64)> = Vec::with_capacity(receivers.len());
            for rx in receivers {
                results.push(rx.recv().unwrap_or((1, 0.0)));
            }
            drop(workers);
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let worst_rc = results.iter().map(|(rc, _)| *rc).find(|&rc| rc != 0).unwrap_or(0);
            let per_crate: Vec<String> =
                results.iter().map(|(rc, ms)| format!("{rc}:{ms:.2}")).collect();
            let msg = format!(
                "workspace ok crates={} wall_ms={total_ms:.2} per_crate=[{}]",
                results.len(),
                per_crate.join(",")
            );
            let _ = write_response(&mut stream, worst_rc, &msg);
            continue;
        }

        let prev_cwd = std::env::current_dir().ok();
        if !cwd.is_empty() {
            if let Err(err) = std::env::set_current_dir(&cwd) {
                let _ = write_response(&mut stream, 1, &format!("chdir `{cwd}` failed: {err}"));
                continue;
            }
        }

        // Apply request-scoped env overrides and remember old values to restore cleanly.
        let mut saved_env: Vec<(String, Option<std::ffi::OsString>)> =
            Vec::with_capacity(env_vars.len());
        for (k, v) in &env_vars {
            saved_env.push((k.clone(), std::env::var_os(k)));
            // SAFETY: Request handling in the server loop is serialized at session boundary.
            unsafe {
                std::env::set_var(k, v);
            }
        }

        let t0 = Instant::now();
        let mut callbacks = TimePassesCallbacks::default();
        let exit_code = catch_with_exit_code(|| run_compiler(&args, &mut callbacks));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        for (k, old) in saved_env {
            // SAFETY: Restoring request-scoped env variables after session exit.
            unsafe {
                match old {
                    Some(v) => std::env::set_var(&k, v),
                    None => std::env::remove_var(&k),
                }
            }
        }
        if let Some(prev) = prev_cwd {
            let _ = std::env::set_current_dir(prev);
        }

        let cache_entries = rustc_middle::rustc_kfrc_dod::global_metadata_cache().len();
        let inmem_entries = rustc_middle::rustc_kfrc_dod::global_inmem_rmeta().len();
        let msg = format!(
            "ok elapsed_ms={elapsed_ms:.2} cstore_cache={cache_entries} inmem_rmeta={inmem_entries}"
        );
        let _ = write_response(&mut stream, exit_code, &msg);
    }

    let _ = std::fs::remove_file(path);
    std::process::exit(0)
}

#[cfg(unix)]
fn write_response(
    stream: &mut std::os::unix::net::UnixStream,
    exit_code: i32,
    msg: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let msg_b = msg.as_bytes();
    let mut hdr = [0u8; 8];
    hdr[0..4].copy_from_slice(&exit_code.to_le_bytes());
    hdr[4..8].copy_from_slice(&(msg_b.len() as u32).to_le_bytes());
    stream.write_all(&hdr)?;
    stream.write_all(msg_b)?;
    stream.flush()
}

#[cfg(unix)]
fn decode_request(mut buf: &[u8]) -> Option<(String, Vec<String>, Vec<(String, String)>)> {
    fn read_u32(b: &mut &[u8]) -> Option<u32> {
        if b.len() < 4 {
            return None;
        }
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        *b = &b[4..];
        Some(v)
    }
    fn read_str(b: &mut &[u8]) -> Option<String> {
        let len = read_u32(b)? as usize;
        if b.len() < len {
            return None;
        }
        let s = std::str::from_utf8(&b[..len]).ok()?.to_owned();
        *b = &b[len..];
        Some(s)
    }

    let cwd = read_str(&mut buf)?;
    let nargs = read_u32(&mut buf)? as usize;
    let mut args = Vec::with_capacity(nargs);
    for _ in 0..nargs {
        args.push(read_str(&mut buf)?);
    }
    let nenv = read_u32(&mut buf)? as usize;
    let mut env_vars = Vec::with_capacity(nenv);
    for _ in 0..nenv {
        let k = read_str(&mut buf)?;
        let v = read_str(&mut buf)?;
        env_vars.push((k, v));
    }
    Some((cwd, args, env_vars))
}

#[cfg(not(unix))]
pub(crate) fn run_server(_sock_path: &str) -> ! {
    eprintln!("[kfrc-server] Unix domain sockets are only supported on Unix targets");
    std::process::exit(1)
}
