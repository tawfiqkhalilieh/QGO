//! `qgo_sim::net`: Zero-dependency TCP, dynamic OpenSSL TLS 1.2/1.3, and HTTP/1.1 runtime.
//!
//! Uses only Rust `std::net` plus dynamic `dlopen`/`dlsym` FFI to the host system's
//! `libssl` (`libssl.so.3`, `libssl.so.1.1`, `libssl.dylib`) so QGo requires **zero
//! external Cargo dependencies** and compiles standalone single-file AOT binaries
//! without extra linker flags.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

#[cfg(unix)]
mod tls_ffi {
    use std::ffi::{c_char, c_int, c_long, c_void, CString};
    use std::io::{self, Read, Write};
    use std::net::TcpStream;
    use std::os::unix::io::AsRawFd;
    use std::sync::{Arc, OnceLock};

    const RTLD_NOW: c_int = 2;
    const SSL_FILETYPE_PEM: c_int = 1;
    const SSL_VERIFY_NONE: c_int = 0;
    const SSL_VERIFY_PEER: c_int = 1;
    const SSL_CTRL_SET_TLSEXT_HOSTNAME: c_int = 55;
    const TLSEXT_NAMETYPE_HOST_NAME: c_long = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub struct OpenSslLib {
        _handle: *mut c_void,
        tls_client_method: unsafe extern "C" fn() -> *const c_void,
        tls_server_method: unsafe extern "C" fn() -> *const c_void,
        ssl_ctx_new: unsafe extern "C" fn(*const c_void) -> *mut c_void,
        ssl_ctx_free: unsafe extern "C" fn(*mut c_void),
        ssl_ctx_set_default_verify_paths: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_ctx_set_verify: unsafe extern "C" fn(*mut c_void, c_int, *const c_void),
        ssl_ctx_use_certificate_chain_file: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int,
        ssl_ctx_use_private_key_file: unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int,
        ssl_new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        ssl_free: unsafe extern "C" fn(*mut c_void),
        ssl_set_fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
        ssl_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long,
        ssl_connect: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_accept: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_read: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int,
        ssl_write: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int,
        ssl_shutdown: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    unsafe impl Send for OpenSslLib {}
    unsafe impl Sync for OpenSslLib {}

    static OPENSSL: OnceLock<Result<OpenSslLib, String>> = OnceLock::new();

    unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let ptr = dlsym(handle, cname.as_ptr());
        if ptr.is_null() {
            return Err(format!("OpenSSL symbol `{}` not found", name));
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    pub fn openssl() -> Result<&'static OpenSslLib, String> {
        OPENSSL
            .get_or_init(|| unsafe {
                let candidates = [
                    "libssl.so.3",
                    "libssl.so.1.1",
                    "libssl.so",
                    "libssl.3.dylib",
                    "libssl.1.1.dylib",
                    "libssl.dylib",
                ];
                let mut handle = std::ptr::null_mut();
                for name in candidates {
                    if let Ok(cstr) = CString::new(name) {
                        let h = dlopen(cstr.as_ptr(), RTLD_NOW);
                        if !h.is_null() {
                            handle = h;
                            break;
                        }
                    }
                }
                if handle.is_null() {
                    return Err("could not load system OpenSSL (libssl.so.3 / libssl.dylib)".to_string());
                }
                Ok(OpenSslLib {
                    _handle: handle,
                    tls_client_method: load_sym(handle, "TLS_client_method")?,
                    tls_server_method: load_sym(handle, "TLS_server_method")?,
                    ssl_ctx_new: load_sym(handle, "SSL_CTX_new")?,
                    ssl_ctx_free: load_sym(handle, "SSL_CTX_free")?,
                    ssl_ctx_set_default_verify_paths: load_sym(handle, "SSL_CTX_set_default_verify_paths")?,
                    ssl_ctx_set_verify: load_sym(handle, "SSL_CTX_set_verify")?,
                    ssl_ctx_use_certificate_chain_file: load_sym(handle, "SSL_CTX_use_certificate_chain_file")?,
                    ssl_ctx_use_private_key_file: load_sym(handle, "SSL_CTX_use_PrivateKey_file")?,
                    ssl_new: load_sym(handle, "SSL_new")?,
                    ssl_free: load_sym(handle, "SSL_free")?,
                    ssl_set_fd: load_sym(handle, "SSL_set_fd")?,
                    ssl_ctrl: load_sym(handle, "SSL_ctrl")?,
                    ssl_connect: load_sym(handle, "SSL_connect")?,
                    ssl_accept: load_sym(handle, "SSL_accept")?,
                    ssl_read: load_sym(handle, "SSL_read")?,
                    ssl_write: load_sym(handle, "SSL_write")?,
                    ssl_shutdown: load_sym(handle, "SSL_shutdown")?,
                })
            })
            .as_ref()
            .map_err(|e| e.clone())
    }

    pub struct TlsServerCtx {
        ctx: *mut c_void,
        lib: &'static OpenSslLib,
    }

    unsafe impl Send for TlsServerCtx {}
    unsafe impl Sync for TlsServerCtx {}

    impl TlsServerCtx {
        pub fn new(cert_path: &str, key_path: &str) -> Result<Self, String> {
            let lib = openssl()?;
            let c_cert = CString::new(cert_path).map_err(|e| e.to_string())?;
            let c_key = CString::new(key_path).map_err(|e| e.to_string())?;
            unsafe {
                let method = (lib.tls_server_method)();
                let ctx = (lib.ssl_ctx_new)(method);
                if ctx.is_null() {
                    return Err("SSL_CTX_new (server) failed".to_string());
                }
                if (lib.ssl_ctx_use_certificate_chain_file)(ctx, c_cert.as_ptr()) != 1 {
                    (lib.ssl_ctx_free)(ctx);
                    return Err(format!("failed to load TLS certificate file `{}`", cert_path));
                }
                if (lib.ssl_ctx_use_private_key_file)(ctx, c_key.as_ptr(), SSL_FILETYPE_PEM) != 1 {
                    (lib.ssl_ctx_free)(ctx);
                    return Err(format!("failed to load TLS private key file `{}`", key_path));
                }
                Ok(Self { ctx, lib })
            }
        }
    }

    impl Drop for TlsServerCtx {
        fn drop(&mut self) {
            unsafe {
                if !self.ctx.is_null() {
                    (self.lib.ssl_ctx_free)(self.ctx);
                    self.ctx = std::ptr::null_mut();
                }
            }
        }
    }

    pub struct TlsStream {
        _tcp: TcpStream,
        ssl: *mut c_void,
        owned_ctx: Option<*mut c_void>,
        _shared_ctx: Option<Arc<TlsServerCtx>>,
        lib: &'static OpenSslLib,
    }

    unsafe impl Send for TlsStream {}

    impl TlsStream {
        pub fn connect(tcp: TcpStream, host: &str, insecure: bool) -> Result<Self, String> {
            let lib = openssl()?;
            let c_host = CString::new(host).map_err(|e| e.to_string())?;
            unsafe {
                let method = (lib.tls_client_method)();
                let ctx = (lib.ssl_ctx_new)(method);
                if ctx.is_null() {
                    return Err("SSL_CTX_new (client) failed".to_string());
                }
                if insecure {
                    (lib.ssl_ctx_set_verify)(ctx, SSL_VERIFY_NONE, std::ptr::null());
                } else {
                    (lib.ssl_ctx_set_default_verify_paths)(ctx);
                    (lib.ssl_ctx_set_verify)(ctx, SSL_VERIFY_PEER, std::ptr::null());
                }
                let ssl = (lib.ssl_new)(ctx);
                if ssl.is_null() {
                    (lib.ssl_ctx_free)(ctx);
                    return Err("SSL_new failed".to_string());
                }
                // Set SNI hostname extension
                (lib.ssl_ctrl)(
                    ssl,
                    SSL_CTRL_SET_TLSEXT_HOSTNAME,
                    TLSEXT_NAMETYPE_HOST_NAME,
                    c_host.as_ptr() as *mut c_void,
                );
                if (lib.ssl_set_fd)(ssl, tcp.as_raw_fd()) != 1 {
                    (lib.ssl_free)(ssl);
                    (lib.ssl_ctx_free)(ctx);
                    return Err("SSL_set_fd failed".to_string());
                }
                if (lib.ssl_connect)(ssl) != 1 {
                    (lib.ssl_free)(ssl);
                    (lib.ssl_ctx_free)(ctx);
                    return Err(format!("TLS handshake failed connecting to `{}`", host));
                }
                Ok(Self {
                    _tcp: tcp,
                    ssl,
                    owned_ctx: Some(ctx),
                    _shared_ctx: None,
                    lib,
                })
            }
        }

        pub fn accept(tcp: TcpStream, server_ctx: Arc<TlsServerCtx>) -> Result<Self, String> {
            let lib = server_ctx.lib;
            unsafe {
                let ssl = (lib.ssl_new)(server_ctx.ctx);
                if ssl.is_null() {
                    return Err("SSL_new (server accept) failed".to_string());
                }
                if (lib.ssl_set_fd)(ssl, tcp.as_raw_fd()) != 1 {
                    (lib.ssl_free)(ssl);
                    return Err("SSL_set_fd (server accept) failed".to_string());
                }
                if (lib.ssl_accept)(ssl) != 1 {
                    (lib.ssl_free)(ssl);
                    return Err("TLS server handshake (SSL_accept) failed".to_string());
                }
                Ok(Self {
                    _tcp: tcp,
                    ssl,
                    owned_ctx: None,
                    _shared_ctx: Some(server_ctx),
                    lib,
                })
            }
        }
    }

    impl Read for TlsStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let len = buf.len().min(c_int::MAX as usize) as c_int;
            let n = unsafe { (self.lib.ssl_read)(self.ssl, buf.as_mut_ptr() as *mut c_void, len) };
            if n > 0 {
                Ok(n as usize)
            } else {
                Ok(0)
            }
        }
    }

    impl Write for TlsStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let len = buf.len().min(c_int::MAX as usize) as c_int;
            let n = unsafe { (self.lib.ssl_write)(self.ssl, buf.as_ptr() as *const c_void, len) };
            if n > 0 {
                Ok(n as usize)
            } else {
                Err(io::Error::other("SSL_write failed"))
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for TlsStream {
        fn drop(&mut self) {
            unsafe {
                if !self.ssl.is_null() {
                    let _ = (self.lib.ssl_shutdown)(self.ssl);
                    (self.lib.ssl_free)(self.ssl);
                    self.ssl = std::ptr::null_mut();
                }
                if let Some(ctx) = self.owned_ctx.take() {
                    (self.lib.ssl_ctx_free)(ctx);
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod tls_ffi {
    use std::io::{self, Read, Write};
    use std::net::TcpStream;
    use std::sync::Arc;

    pub struct TlsServerCtx;
    impl TlsServerCtx {
        pub fn new(_cert_path: &str, _key_path: &str) -> Result<Self, String> {
            Err("TLS server sockets require OpenSSL libssl (Unix/macOS)".to_string())
        }
    }

    pub struct TlsStream;
    impl TlsStream {
        pub fn connect(_tcp: TcpStream, _host: &str, _insecure: bool) -> Result<Self, String> {
            Err("direct TLS client sockets require OpenSSL libssl; use http.Get/Post".to_string())
        }
        pub fn accept(_tcp: TcpStream, _ctx: Arc<TlsServerCtx>) -> Result<Self, String> {
            Err("TLS server sockets require OpenSSL libssl".to_string())
        }
    }
    impl Read for TlsStream {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            Ok(0)
        }
    }
    impl Write for TlsStream {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("TLS unsupported"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
}

enum NetConn {
    Tcp(TcpStream),
    Tls(tls_ffi::TlsStream),
}

impl Read for NetConn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            NetConn::Tcp(s) => s.read(buf),
            NetConn::Tls(s) => s.read(buf),
        }
    }
}

impl Write for NetConn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            NetConn::Tcp(s) => s.write(buf),
            NetConn::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            NetConn::Tcp(s) => s.flush(),
            NetConn::Tls(s) => s.flush(),
        }
    }
}

enum NetListener {
    Tcp(TcpListener),
    Tls {
        listener: TcpListener,
        ctx: Arc<tls_ffi::TlsServerCtx>,
    },
}

/// Stateful handle-based TCP/TLS/HTTP runtime embedded in `QGoVM`.
pub struct NetRuntime {
    next_id: i64,
    conns: HashMap<i64, NetConn>,
    listeners: HashMap<i64, NetListener>,
    pub last_error: String,
}

impl NetRuntime {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            conns: HashMap::new(),
            listeners: HashMap::new(),
            last_error: String::new(),
        }
    }

    fn alloc_id(&mut self) -> i64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn dial(&mut self, addr: &str) -> i64 {
        match TcpStream::connect(addr) {
            Ok(s) => {
                let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
                let _ = s.set_write_timeout(Some(Duration::from_secs(30)));
                self.last_error.clear();
                let id = self.alloc_id();
                self.conns.insert(id, NetConn::Tcp(s));
                id
            }
            Err(e) => {
                self.last_error = format!("dial `{}` failed: {}", addr, e);
                -1
            }
        }
    }

    pub fn dial_tls(&mut self, host: &str, port: i64, insecure: bool) -> i64 {
        let addr = format!("{}:{}", host, port);
        let tcp = match TcpStream::connect(&addr) {
            Ok(s) => s,
            Err(e) => {
                self.last_error = format!("dial_tls `{}` failed: {}", addr, e);
                return -1;
            }
        };
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(30)));
        match tls_ffi::TlsStream::connect(tcp, host, insecure) {
            Ok(tls) => {
                self.last_error.clear();
                let id = self.alloc_id();
                self.conns.insert(id, NetConn::Tls(tls));
                id
            }
            Err(e) => {
                self.last_error = e;
                -1
            }
        }
    }

    pub fn listen(&mut self, addr: &str) -> i64 {
        match TcpListener::bind(addr) {
            Ok(l) => {
                self.last_error.clear();
                let id = self.alloc_id();
                self.listeners.insert(id, NetListener::Tcp(l));
                id
            }
            Err(e) => {
                self.last_error = format!("listen `{}` failed: {}", addr, e);
                -1
            }
        }
    }

    pub fn listen_tls(&mut self, addr: &str, cert_path: &str, key_path: &str) -> i64 {
        let ctx = match tls_ffi::TlsServerCtx::new(cert_path, key_path) {
            Ok(c) => Arc::new(c),
            Err(e) => {
                self.last_error = e;
                return -1;
            }
        };
        match TcpListener::bind(addr) {
            Ok(listener) => {
                self.last_error.clear();
                let id = self.alloc_id();
                self.listeners.insert(id, NetListener::Tls { listener, ctx });
                id
            }
            Err(e) => {
                self.last_error = format!("listen_tls `{}` failed: {}", addr, e);
                -1
            }
        }
    }

    pub fn local_addr(&self, listener_id: i64) -> String {
        match self.listeners.get(&listener_id) {
            Some(NetListener::Tcp(l)) | Some(NetListener::Tls { listener: l, .. }) => {
                l.local_addr().map(|a| a.to_string()).unwrap_or_default()
            }
            None => String::new(),
        }
    }

    pub fn accept(&mut self, listener_id: i64) -> i64 {
        let accepted = match self.listeners.get(&listener_id) {
            Some(NetListener::Tcp(l)) => match l.accept() {
                Ok((s, _)) => Ok(NetConn::Tcp(s)),
                Err(e) => Err(format!("accept failed: {}", e)),
            },
            Some(NetListener::Tls { listener, ctx }) => match listener.accept() {
                Ok((s, _)) => tls_ffi::TlsStream::accept(s, Arc::clone(ctx)).map(NetConn::Tls),
                Err(e) => Err(format!("accept (TLS) failed: {}", e)),
            },
            None => Err(format!("invalid listener handle {}", listener_id)),
        };
        match accepted {
            Ok(conn) => {
                self.last_error.clear();
                let id = self.alloc_id();
                self.conns.insert(id, conn);
                id
            }
            Err(e) => {
                self.last_error = e;
                -1
            }
        }
    }

    pub fn read(&mut self, conn_id: i64, max_bytes: usize) -> String {
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            self.last_error = format!("invalid connection handle {}", conn_id);
            return String::new();
        };
        let cap = max_bytes.clamp(1, 4 * 1024 * 1024);
        let mut buf = vec![0u8; cap];
        match conn.read(&mut buf) {
            Ok(n) => {
                self.last_error.clear();
                buf.truncate(n);
                String::from_utf8_lossy(&buf).into_owned()
            }
            Err(e) => {
                self.last_error = format!("read failed: {}", e);
                String::new()
            }
        }
    }

    pub fn read_all(&mut self, conn_id: i64) -> String {
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            self.last_error = format!("invalid connection handle {}", conn_id);
            return String::new();
        };
        let mut out = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match conn.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&chunk[..n]),
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn write(&mut self, conn_id: i64, data: &str) -> i64 {
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            self.last_error = format!("invalid connection handle {}", conn_id);
            return -1;
        };
        match conn.write_all(data.as_bytes()) {
            Ok(()) => {
                let _ = conn.flush();
                self.last_error.clear();
                data.len() as i64
            }
            Err(e) => {
                self.last_error = format!("write failed: {}", e);
                -1
            }
        }
    }

    pub fn close(&mut self, handle_id: i64) -> bool {
        if self.conns.remove(&handle_id).is_some() {
            return true;
        }
        self.listeners.remove(&handle_id).is_some()
    }

    /// Executes an HTTP/1.1 or HTTPS/1.1 request and returns
    /// `[status_code_str, status_text, headers_raw, body, error_str]`.
    pub fn http_request_raw(
        &mut self,
        method: &str,
        url: &str,
        headers_raw: &str,
        body: &str,
        insecure: bool,
    ) -> Vec<String> {
        let mut current_url = url.to_string();
        let mut current_method = method.to_uppercase();
        let mut current_body = body.to_string();

        for _redirect in 0..5 {
            let parsed = match parse_http_url(&current_url) {
                Ok(p) => p,
                Err(e) => {
                    self.last_error = e.clone();
                    return vec!["0".into(), "".into(), "".into(), "".into(), e];
                }
            };

            let req_wire = build_http_request(
                &current_method,
                &parsed.host_header,
                &parsed.path_and_query,
                headers_raw,
                &current_body,
            );

            let raw_resp = if parsed.is_https {
                self.send_https_once(&parsed.host, parsed.port, &req_wire, insecure)
            } else {
                self.send_http_once(&parsed.host, parsed.port, &req_wire)
            };

            let raw_bytes = match raw_resp {
                Ok(b) => b,
                Err(e) => {
                    self.last_error = e.clone();
                    return vec!["0".into(), "".into(), "".into(), "".into(), e];
                }
            };

            let (code, status_text, hdrs_out, resp_body, location) =
                parse_http_response(&raw_bytes);

            if matches!(code, 301 | 302 | 303 | 307 | 308) {
                if let Some(loc) = location {
                    if loc.starts_with("http://") || loc.starts_with("https://") {
                        current_url = loc;
                    } else {
                        let scheme = if parsed.is_https { "https" } else { "http" };
                        current_url = format!("{}://{}{}", scheme, parsed.host_header, loc);
                    }
                    if code == 303 {
                        current_method = "GET".to_string();
                        current_body.clear();
                    }
                    continue;
                }
            }

            self.last_error.clear();
            return vec![
                code.to_string(),
                status_text,
                hdrs_out,
                resp_body,
                String::new(),
            ];
        }

        let err = "too many HTTP redirects (>5)".to_string();
        self.last_error = err.clone();
        vec!["0".into(), "".into(), "".into(), "".into(), err]
    }

    fn send_http_once(&self, host: &str, port: u16, wire: &str) -> Result<Vec<u8>, String> {
        let mut stream = TcpStream::connect((host, port))
            .map_err(|e| format!("HTTP connect `{}:{}` failed: {}", host, port, e))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        stream
            .write_all(wire.as_bytes())
            .map_err(|e| format!("HTTP write failed: {}", e))?;
        let _ = stream.flush();
        let mut resp = Vec::new();
        let _ = stream.read_to_end(&mut resp);
        Ok(resp)
    }

    fn send_https_once(
        &self,
        host: &str,
        port: u16,
        wire: &str,
        insecure: bool,
    ) -> Result<Vec<u8>, String> {
        let tcp = TcpStream::connect((host, port))
            .map_err(|e| format!("HTTPS connect `{}:{}` failed: {}", host, port, e))?;
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(30)));
        let mut tls = tls_ffi::TlsStream::connect(tcp, host, insecure)?;
        tls.write_all(wire.as_bytes())
            .map_err(|e| format!("HTTPS write failed: {}", e))?;
        let _ = tls.flush();
        let mut resp = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match tls.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => resp.extend_from_slice(&buf[..n]),
                Err(_) => break,
            }
        }
        Ok(resp)
    }
}

impl Default for NetRuntime {
    fn default() -> Self {
        Self::new()
    }
}

struct ParsedUrl {
    is_https: bool,
    host: String,
    port: u16,
    host_header: String,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("unsupported URL scheme in `{}` (expected http:// or https://)", url));
    };

    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };

    let default_port: u16 = if is_https { 443 } else { 80 };
    let (host, port) = if let Some(colon) = authority.rfind(':') {
        let h = &authority[..colon];
        let p = authority[colon + 1..]
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL `{}`", url))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), default_port)
    };

    if host.is_empty() {
        return Err(format!("empty host in URL `{}`", url));
    }

    let host_header = if port == default_port {
        host.clone()
    } else {
        format!("{}:{}", host, port)
    };

    Ok(ParsedUrl {
        is_https,
        host,
        port,
        host_header,
        path_and_query,
    })
}

fn build_http_request(
    method: &str,
    host_header: &str,
    path_and_query: &str,
    headers_raw: &str,
    body: &str,
) -> String {
    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: qgo/1.0\r\nConnection: close\r\n",
        method, path_and_query, host_header
    );
    let mut has_content_length = false;
    for line in headers_raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.to_ascii_lowercase().starts_with("content-length:") {
            has_content_length = true;
        }
        req.push_str(t);
        req.push_str("\r\n");
    }
    if !body.is_empty() && !has_content_length {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    req.push_str(body);
    req
}

pub fn decode_chunked_body(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + rel_end]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_size) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        pos += rel_end + 2;
        if chunk_size == 0 {
            break;
        }
        let end = (pos + chunk_size).min(raw.len());
        out.extend_from_slice(&raw[pos..end]);
        pos = end;
        if raw[pos..].starts_with(b"\r\n") {
            pos += 2;
        }
    }
    out
}

fn parse_http_response(raw: &[u8]) -> (u16, String, String, String, Option<String>) {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| (i, 4usize))
        .or_else(|| raw.windows(2).position(|w| w == b"\n\n").map(|i| (i, 2usize)));

    let (head_bytes, body_bytes) = match split {
        Some((idx, sep_len)) => (&raw[..idx], &raw[idx + sep_len..]),
        None => (raw, &[][..]),
    };

    let head_str = String::from_utf8_lossy(head_bytes);
    let mut lines = head_str.lines();
    let status_line = lines.next().unwrap_or("").trim();
    let mut parts = status_line.splitn(3, ' ');
    let _ver = parts.next().unwrap_or("HTTP/1.1");
    let code = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let status_text = parts.next().unwrap_or("").trim().to_string();

    let mut hdrs_out = String::new();
    let mut is_chunked = false;
    let mut location: Option<String> = None;

    for line in lines {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((k, v)) = t.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            if kl == "location" {
                location = Some(vt.to_string());
            }
            hdrs_out.push_str(k.trim());
            hdrs_out.push_str(": ");
            hdrs_out.push_str(vt);
            hdrs_out.push('\n');
        }
    }

    let body = if is_chunked {
        String::from_utf8_lossy(&decode_chunked_body(body_bytes)).into_owned()
    } else {
        String::from_utf8_lossy(body_bytes).into_owned()
    };

    (code, status_text, hdrs_out, body, location)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::thread;

    #[test]
    fn test_tcp_dial_listen_accept_read_write() {
        let mut srv = NetRuntime::new();
        let ln = srv.listen("127.0.0.1:0");
        assert!(ln > 0, "listen failed: {}", srv.last_error);
        let addr = srv.local_addr(ln);

        let handle = thread::spawn(move || {
            let conn = srv.accept(ln);
            assert!(conn > 0, "accept failed: {}", srv.last_error);
            let msg = srv.read(conn, 1024);
            assert_eq!(msg, "ping-qgo");
            srv.write(conn, "pong-qgo");
            srv.close(conn);
            srv.close(ln);
        });

        let mut cli = NetRuntime::new();
        let c = cli.dial(&addr);
        assert!(c > 0, "dial failed: {}", cli.last_error);
        assert_eq!(cli.write(c, "ping-qgo"), 8);
        let reply = cli.read(c, 1024);
        assert_eq!(reply, "pong-qgo");
        assert!(cli.close(c));
        handle.join().unwrap();
    }

    #[test]
    fn test_chunked_body_decoding() {
        let raw = b"5\r\nHello\r\n7\r\n, QGo!\n\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(raw), b"Hello, QGo!\n");
    }

    #[cfg(unix)]
    #[test]
    fn test_tls_https_server_and_client_roundtrip() {
        // Generate ephemeral self-signed PEM cert + key using system openssl CLI
        let tmp = std::env::temp_dir().join("qgo_net_tls_unit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let cert = tmp.join("cert.pem");
        let key = tmp.join("key.pem");

        let status = Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-keyout",
                key.to_str().unwrap(),
                "-out",
                cert.to_str().unwrap(),
                "-days",
                "1",
                "-nodes",
                "-subj",
                "/CN=127.0.0.1",
            ])
            .output();
        if status.map(|o| !o.status.success()).unwrap_or(true) {
            let _ = std::fs::remove_dir_all(&tmp);
            return; // skip if openssl binary not installed
        }

        let mut srv = NetRuntime::new();
        let ln = srv.listen_tls("127.0.0.1:0", cert.to_str().unwrap(), key.to_str().unwrap());
        assert!(ln > 0, "listen_tls failed: {}", srv.last_error);
        let addr = srv.local_addr(ln);

        let srv_thread = thread::spawn(move || {
            let conn = srv.accept(ln);
            assert!(conn > 0, "TLS accept failed: {}", srv.last_error);
            let req = srv.read(conn, 4096);
            assert!(req.starts_with("GET /hello HTTP/1.1"), "got req: {}", req);
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 19\r\nConnection: close\r\n\r\n{\"tls\":\"qgo-1.0.0\"}";
            srv.write(conn, resp);
            srv.close(conn);
            srv.close(ln);
        });

        let mut cli = NetRuntime::new();
        let url = format!("https://{}/hello", addr);
        let res = cli.http_request_raw("GET", &url, "X-QGo-Test: 1", "", true);
        assert_eq!(res[4], "", "HTTPS error: {}", res[4]);
        assert_eq!(res[0], "200");
        assert_eq!(res[3], "{\"tls\":\"qgo-1.0.0\"}");

        srv_thread.join().unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
