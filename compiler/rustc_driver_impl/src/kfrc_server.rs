//! Persistent compilation daemon (`rustc --kfrc-server <socket_path>`).
//!
//! Keeps `librustc_driver`, `libLLVM`, `librustc_codegen_kfrc`, and the process-global
//! read-only `PersistentMetadataCache` + `InMemoryRmetaRegistry` warm in memory across
//! multi-crate workspace builds (Topics A & G), eliminating per-crate OS process
//! startup, dynamic linker relocation, and repeated `libcore`/`liballoc`/`libstd`
//! `.rlib` unpacking and metadata validation.
//!
//! Supports three request modes:
//! 1. `__KFRC_STREAM__`: Concurrent per-crate Cargo mode — dispatches incoming
//!    `RUSTC_WRAPPER` requests across a persistent warm worker pool with isolated
//!    `SESSION_GLOBALS`, per-session `logical_env` (zero global `env::set_var` races),
//!    `CwdGate` synchronization, and live framed stderr streaming (so Cargo receives
//!    JSON diagnostics and `artifact-notification` messages immediately).
//! 2. `__KFRC_WORKSPACE__`: Single-request concurrent batch compilation of N crates.
//! 3. Legacy single-crate request: Synchronous request/response compatible with
//!    `scripts/kfrc_dod_bench.py`.

#[cfg(unix)]
struct CwdGate {
    state: std::sync::Mutex<(Option<String>, usize)>,
    cv: std::sync::Condvar,
}

#[cfg(unix)]
struct CwdLease<'a> {
    gate: &'a CwdGate,
    restore_cwd: Option<String>,
}

#[cfg(unix)]
impl Drop for CwdLease<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.saturating_sub(1);
        if st.1 == 0 {
            if let Some(ref prev) = self.restore_cwd {
                if std::env::set_current_dir(prev).is_ok() {
                    st.0 = Some(prev.clone());
                }
            }
            self.gate.cv.notify_all();
        }
    }
}

#[cfg(unix)]
impl CwdGate {
    fn new() -> Self {
        let cur = std::env::current_dir().ok().map(|p| p.to_string_lossy().into_owned());
        Self { state: std::sync::Mutex::new((cur, 0)), cv: std::sync::Condvar::new() }
    }

    fn acquire(&self, cwd: &str) -> Result<CwdLease<'_>, String> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if cwd.is_empty() || st.0.as_deref() == Some(cwd) {
            st.1 += 1;
            return Ok(CwdLease { gate: self, restore_cwd: None });
        }
        while st.1 > 0 {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            if st.0.as_deref() == Some(cwd) {
                st.1 += 1;
                return Ok(CwdLease { gate: self, restore_cwd: None });
            }
        }
        let prev = st.0.clone();
        std::env::set_current_dir(cwd).map_err(|err| format!("chdir `{cwd}` failed: {err}"))?;
        st.0 = Some(cwd.to_owned());
        st.1 = 1;
        Ok(CwdLease { gate: self, restore_cwd: prev })
    }
}

#[cfg(unix)]
struct StreamFrameWriter {
    stream: std::sync::Arc<std::sync::Mutex<std::os::unix::net::UnixStream>>,
}

#[cfg(unix)]
impl std::io::Write for StreamFrameWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut stream = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        let mut hdr = [0u8; 5];
        hdr[0] = 1; // stderr data frame
        hdr[1..5].copy_from_slice(&(buf.len() as u32).to_le_bytes());
        stream.write_all(&hdr)?;
        stream.write_all(buf)?;
        stream.flush()?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let mut stream = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        stream.flush()
    }
}

#[cfg(unix)]
struct KfrcServerCallbacks {
    inner: crate::TimePassesCallbacks,
    env_vars: Vec<(String, String)>,
    stream: Option<std::sync::Arc<std::sync::Mutex<std::os::unix::net::UnixStream>>>,
}

#[cfg(unix)]
impl crate::Callbacks for KfrcServerCallbacks {
    #[allow(rustc::bad_opt_access)]
    fn config(&mut self, config: &mut rustc_interface::interface::Config) {
        self.inner.config(config);
        for (k, v) in &self.env_vars {
            config.opts.logical_env.insert(k.clone(), v.clone());
        }
        if let Some(stream) = self.stream.clone() {
            let error_format = config.opts.error_format;
            let link_only = config.opts.unstable_opts.link_only;
            let ui_testing = config.opts.unstable_opts.ui_testing;
            let ignored_dirs = config.opts.unstable_opts.ignore_directory_in_diagnostics_source_blocks.clone();
            let macro_backtrace = config.opts.unstable_opts.macro_backtrace;
            let track_diagnostics = config.opts.unstable_opts.track_diagnostics;
            let terminal_url = match config.opts.unstable_opts.terminal_urls {
                rustc_errors::TerminalUrl::Auto | rustc_errors::TerminalUrl::No => {
                    rustc_errors::TerminalUrl::No
                }
                rustc_errors::TerminalUrl::Yes => rustc_errors::TerminalUrl::Yes,
            };
            config.psess_created = Some(Box::new(move |psess| {
                if let rustc_session::config::ErrorOutputType::Json {
                    pretty,
                    json_rendered,
                    color_config,
                } = error_format
                {
                    let sm = if link_only { None } else { Some(psess.clone_source_map()) };
                    let translator = rustc_errors::translation::Translator::with_fallback_bundle(
                        crate::DEFAULT_LOCALE_RESOURCES.to_vec(),
                        false,
                    );
                    let emitter = rustc_errors::json::JsonEmitter::new(
                        Box::new(StreamFrameWriter { stream }),
                        sm,
                        translator,
                        pretty,
                        json_rendered,
                        color_config,
                    )
                    .ui_testing(ui_testing)
                    .ignored_directories_in_source_blocks(ignored_dirs)
                    .macro_backtrace(macro_backtrace)
                    .track_diagnostics(track_diagnostics)
                    .terminal_url(terminal_url);
                    psess.dcx().set_emitter(Box::new(emitter));
                }
            }));
        }
    }
}

#[cfg(unix)]
pub(crate) fn run_server(sock_path: &str) -> ! {
    use std::io::{Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Path;
    use std::sync::{Arc, Mutex, mpsc};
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

    let cwd_gate = Arc::new(CwdGate::new());

    // Persistent concurrent worker pool for Cargo `__KFRC_STREAM__` requests.
    // Each worker runs in isolated `WorkspaceCtxt` mode (own 1T Rayon pool + thread-local
    // `SESSION_GLOBALS`, sharing immutable `PersistentMetadataCache` + `WorkspaceMemoryGraph`).
    type StreamJob = (UnixStream, String, Vec<String>, Vec<(String, String)>);
    let (stream_tx, stream_rx) = mpsc::channel::<StreamJob>();
    let shared_stream_rx = Arc::new(Mutex::new(stream_rx));
    let n_workers = std::thread::available_parallelism().map_or(4, usize::from).clamp(4, 32);
    for slot_id in 0..n_workers {
        let rx = Arc::clone(&shared_stream_rx);
        let _ = std::thread::Builder::new()
            .name(format!("kfrc-srv-{slot_id}"))
            .spawn(move || {
                rustc_interface::util::set_workspace_concurrent_thread(true);
                loop {
                    let job = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    };
                    let Ok((stream, _cwd, args, env_vars)) = job else {
                        break;
                    };
                    let shared_stream = Arc::new(Mutex::new(stream));
                    // Client pre-absolutizes all relative CLI paths against its cwd, so
                    // concurrent Cargo jobs execute 100% lock-free with zero global `chdir`.
                    let mut callbacks = KfrcServerCallbacks {
                        inner: TimePassesCallbacks::default(),
                        env_vars,
                        stream: Some(Arc::clone(&shared_stream)),
                    };
                    let exit_code =
                        catch_with_exit_code(|| run_compiler(&args, &mut callbacks));
                    let mut s = shared_stream.lock().unwrap_or_else(|e| e.into_inner());
                    let mut end_hdr = [0u8; 5];
                    end_hdr[0] = 0; // exit status frame
                    end_hdr[1..5].copy_from_slice(&exit_code.to_le_bytes());
                    let _ = s.write_all(&end_hdr);
                    let _ = s.flush();
                }
            });
    }

    eprintln!(
        "[kfrc-server] listening on {sock_path} (workers={n_workers}, persistent CStore + concurrent Cargo streaming active)"
    );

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

        // Concurrent streaming Cargo request: dispatch immediately without blocking accept loop!
        if args.first().map(|s| s.as_str()) == Some("__KFRC_STREAM__") {
            let real_args: Vec<String> = args.into_iter().skip(1).collect();
            let _ = stream_tx.send((stream, cwd, real_args, env_vars));
            continue;
        }

        // KFRC-PATCH: Wave 3 — Single-process concurrent `WorkspaceCtxt` batch compilation.
        // Protocol: args = ["__KFRC_WORKSPACE__", crate1_args..., "__KFRC_SEP__", crate2_args..., ...]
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

        // Legacy synchronous single-crate request (e.g. `scripts/kfrc_dod_bench.py` with `-Zthreads=N`).
        let _lease = match cwd_gate.acquire(&cwd) {
            Ok(l) => l,
            Err(err) => {
                let _ = write_response(&mut stream, 1, &err);
                continue;
            }
        };

        let t0 = Instant::now();
        let mut callbacks = KfrcServerCallbacks {
            inner: TimePassesCallbacks::default(),
            env_vars,
            stream: None,
        };
        let exit_code = catch_with_exit_code(|| run_compiler(&args, &mut callbacks));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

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
