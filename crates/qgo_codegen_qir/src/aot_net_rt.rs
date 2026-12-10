//! Self-contained, zero-dependency Rust TCP / dynamic OpenSSL TLS / HTTP/1.1 runtime
//! embedded on demand into Native AOT binaries (`--target=rs` / `--target=native`)
//! whenever a QGo program invokes `net_*` or `http_request_raw` intrinsics.

pub const AOT_NET_RUNTIME_SRC: &str = r#"
// --- QGo Zero-Dependency TCP / Dynamic OpenSSL TLS / HTTP/1.1 Runtime ---
mod qgo_net_rt {
    use std::collections::HashMap;
    use std::io::{self, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Duration;

    #[cfg(unix)]
    mod tls {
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
                    let mut handle = std::ptr::null_mut();
                    for name in [
                        "libssl.so.3", "libssl.so.1.1", "libssl.so",
                        "libssl.3.dylib", "libssl.1.1.dylib", "libssl.dylib",
                    ] {
                        if let Ok(cstr) = CString::new(name) {
                            let h = dlopen(cstr.as_ptr(), RTLD_NOW);
                            if !h.is_null() { handle = h; break; }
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

        pub struct TlsServerCtx { ctx: *mut c_void, lib: &'static OpenSslLib }
        unsafe impl Send for TlsServerCtx {}
        unsafe impl Sync for TlsServerCtx {}
        impl TlsServerCtx {
            pub fn new(cert: &str, key: &str) -> Result<Self, String> {
                let lib = openssl()?;
                let cc = CString::new(cert).map_err(|e| e.to_string())?;
                let ck = CString::new(key).map_err(|e| e.to_string())?;
                unsafe {
                    let ctx = (lib.ssl_ctx_new)((lib.tls_server_method)());
                    if ctx.is_null() { return Err("SSL_CTX_new failed".into()); }
                    if (lib.ssl_ctx_use_certificate_chain_file)(ctx, cc.as_ptr()) != 1 {
                        (lib.ssl_ctx_free)(ctx);
                        return Err(format!("failed to load cert `{}`", cert));
                    }
                    if (lib.ssl_ctx_use_private_key_file)(ctx, ck.as_ptr(), SSL_FILETYPE_PEM) != 1 {
                        (lib.ssl_ctx_free)(ctx);
                        return Err(format!("failed to load key `{}`", key));
                    }
                    Ok(Self { ctx, lib })
                }
            }
        }
        impl Drop for TlsServerCtx {
            fn drop(&mut self) { unsafe { if !self.ctx.is_null() { (self.lib.ssl_ctx_free)(self.ctx); } } }
        }

        pub struct TlsStream {
            _tcp: TcpStream,
            ssl: *mut c_void,
            owned_ctx: Option<*mut c_void>,
            _shared_ctx: Option<Arc<TlsServerCtx>>,
            lib: &'static OpenSslLib,
        }
        impl TlsStream {
            pub fn connect(tcp: TcpStream, host: &str, insecure: bool) -> Result<Self, String> {
                let lib = openssl()?;
                let ch = CString::new(host).map_err(|e| e.to_string())?;
                unsafe {
                    let ctx = (lib.ssl_ctx_new)((lib.tls_client_method)());
                    if ctx.is_null() { return Err("SSL_CTX_new failed".into()); }
                    if insecure {
                        (lib.ssl_ctx_set_verify)(ctx, SSL_VERIFY_NONE, std::ptr::null());
                    } else {
                        (lib.ssl_ctx_set_default_verify_paths)(ctx);
                        (lib.ssl_ctx_set_verify)(ctx, SSL_VERIFY_PEER, std::ptr::null());
                    }
                    let ssl = (lib.ssl_new)(ctx);
                    if ssl.is_null() { (lib.ssl_ctx_free)(ctx); return Err("SSL_new failed".into()); }
                    (lib.ssl_ctrl)(ssl, SSL_CTRL_SET_TLSEXT_HOSTNAME, TLSEXT_NAMETYPE_HOST_NAME, ch.as_ptr() as *mut c_void);
                    if (lib.ssl_set_fd)(ssl, tcp.as_raw_fd()) != 1 || (lib.ssl_connect)(ssl) != 1 {
                        (lib.ssl_free)(ssl); (lib.ssl_ctx_free)(ctx);
                        return Err(format!("TLS connect failed to `{}`", host));
                    }
                    Ok(Self { _tcp: tcp, ssl, owned_ctx: Some(ctx), _shared_ctx: None, lib })
                }
            }
            pub fn accept(tcp: TcpStream, server_ctx: Arc<TlsServerCtx>) -> Result<Self, String> {
                let lib = server_ctx.lib;
                unsafe {
                    let ssl = (lib.ssl_new)(server_ctx.ctx);
                    if ssl.is_null() { return Err("SSL_new failed".into()); }
                    if (lib.ssl_set_fd)(ssl, tcp.as_raw_fd()) != 1 || (lib.ssl_accept)(ssl) != 1 {
                        (lib.ssl_free)(ssl);
                        return Err("TLS accept failed".into());
                    }
                    Ok(Self { _tcp: tcp, ssl, owned_ctx: None, _shared_ctx: Some(server_ctx), lib })
                }
            }
        }
        impl Read for TlsStream {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = unsafe { (self.lib.ssl_read)(self.ssl, buf.as_mut_ptr() as *mut c_void, buf.len().min(c_int::MAX as usize) as c_int) };
                Ok(if n > 0 { n as usize } else { 0 })
            }
        }
        impl Write for TlsStream {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let n = unsafe { (self.lib.ssl_write)(self.ssl, buf.as_ptr() as *const c_void, buf.len().min(c_int::MAX as usize) as c_int) };
                if n > 0 { Ok(n as usize) } else { Err(io::Error::other("SSL_write failed")) }
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        impl Drop for TlsStream {
            fn drop(&mut self) {
                unsafe {
                    if !self.ssl.is_null() { let _ = (self.lib.ssl_shutdown)(self.ssl); (self.lib.ssl_free)(self.ssl); }
                    if let Some(ctx) = self.owned_ctx.take() { (self.lib.ssl_ctx_free)(ctx); }
                }
            }
        }
    }

    #[cfg(not(unix))]
    mod tls {
        use std::io::{self, Read, Write};
        use std::net::TcpStream;
        use std::sync::Arc;
        pub struct TlsServerCtx;
        impl TlsServerCtx { pub fn new(_c: &str, _k: &str) -> Result<Self, String> { Err("TLS requires OpenSSL libssl".into()) } }
        pub struct TlsStream;
        impl TlsStream {
            pub fn connect(_t: TcpStream, _h: &str, _i: bool) -> Result<Self, String> { Err("TLS requires OpenSSL libssl".into()) }
            pub fn accept(_t: TcpStream, _c: Arc<TlsServerCtx>) -> Result<Self, String> { Err("TLS requires OpenSSL libssl".into()) }
        }
        impl Read for TlsStream { fn read(&mut self, _b: &mut [u8]) -> io::Result<usize> { Ok(0) } }
        impl Write for TlsStream {
            fn write(&mut self, _b: &[u8]) -> io::Result<usize> { Err(io::Error::other("TLS unsupported")) }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
    }

    unsafe impl Send for tls::TlsStream {}

    enum Conn { Tcp(TcpStream), Tls(tls::TlsStream) }
    impl Read for Conn {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            match self { Conn::Tcp(s) => s.read(b), Conn::Tls(s) => s.read(b) }
        }
    }
    impl Write for Conn {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            match self { Conn::Tcp(s) => s.write(b), Conn::Tls(s) => s.write(b) }
        }
        fn flush(&mut self) -> io::Result<()> {
            match self { Conn::Tcp(s) => s.flush(), Conn::Tls(s) => s.flush() }
        }
    }
    enum Listener { Tcp(TcpListener), Tls(TcpListener, Arc<tls::TlsServerCtx>) }

    struct State {
        next_id: i64,
        conns: HashMap<i64, Conn>,
        listeners: HashMap<i64, Listener>,
        last_error: String,
    }
    impl State {
        fn new() -> Self { Self { next_id: 1, conns: HashMap::new(), listeners: HashMap::new(), last_error: String::new() } }
        fn id(&mut self) -> i64 { let i = self.next_id; self.next_id += 1; i }
    }

    fn rt() -> &'static Mutex<State> {
        static RT: OnceLock<Mutex<State>> = OnceLock::new();
        RT.get_or_init(|| Mutex::new(State::new()))
    }

    pub fn dial(addr: &str) -> i64 {
        let mut st = rt().lock().unwrap();
        match TcpStream::connect(addr) {
            Ok(s) => { let _ = s.set_read_timeout(Some(Duration::from_secs(30))); let id = st.id(); st.conns.insert(id, Conn::Tcp(s)); st.last_error.clear(); id }
            Err(e) => { st.last_error = e.to_string(); -1 }
        }
    }
    pub fn dial_tls(host: &str, port: i64, insecure: bool) -> i64 {
        let mut st = rt().lock().unwrap();
        let tcp = match TcpStream::connect(format!("{}:{}", host, port)) {
            Ok(s) => s, Err(e) => { st.last_error = e.to_string(); return -1; }
        };
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));
        match tls::TlsStream::connect(tcp, host, insecure) {
            Ok(t) => { let id = st.id(); st.conns.insert(id, Conn::Tls(t)); st.last_error.clear(); id }
            Err(e) => { st.last_error = e; -1 }
        }
    }
    pub fn listen(addr: &str) -> i64 {
        let mut st = rt().lock().unwrap();
        match TcpListener::bind(addr) {
            Ok(l) => { let id = st.id(); st.listeners.insert(id, Listener::Tcp(l)); st.last_error.clear(); id }
            Err(e) => { st.last_error = e.to_string(); -1 }
        }
    }
    pub fn listen_tls(addr: &str, cert: &str, key: &str) -> i64 {
        let mut st = rt().lock().unwrap();
        let ctx = match tls::TlsServerCtx::new(cert, key) {
            Ok(c) => Arc::new(c), Err(e) => { st.last_error = e; return -1; }
        };
        match TcpListener::bind(addr) {
            Ok(l) => { let id = st.id(); st.listeners.insert(id, Listener::Tls(l, ctx)); st.last_error.clear(); id }
            Err(e) => { st.last_error = e.to_string(); -1 }
        }
    }
    pub fn local_addr(lid: i64) -> String {
        let st = rt().lock().unwrap();
        match st.listeners.get(&lid) {
            Some(Listener::Tcp(l)) | Some(Listener::Tls(l, _)) => l.local_addr().map(|a| a.to_string()).unwrap_or_default(),
            None => String::new(),
        }
    }
    pub fn accept(lid: i64) -> i64 {
        let mut st = rt().lock().unwrap();
        let res = match st.listeners.get(&lid) {
            Some(Listener::Tcp(l)) => l.accept().map(|(s, _)| Conn::Tcp(s)).map_err(|e| e.to_string()),
            Some(Listener::Tls(l, ctx)) => match l.accept() {
                Ok((s, _)) => tls::TlsStream::accept(s, Arc::clone(ctx)).map(Conn::Tls),
                Err(e) => Err(e.to_string()),
            },
            None => Err("invalid listener".into()),
        };
        match res {
            Ok(c) => { let id = st.id(); st.conns.insert(id, c); st.last_error.clear(); id }
            Err(e) => { st.last_error = e; -1 }
        }
    }
    pub fn read(cid: i64, max_b: i64) -> String {
        let mut st = rt().lock().unwrap();
        let Some(c) = st.conns.get_mut(&cid) else { return String::new(); };
        let mut buf = vec![0u8; (max_b.max(1) as usize).min(4 * 1024 * 1024)];
        match c.read(&mut buf) {
            Ok(n) => { buf.truncate(n); String::from_utf8_lossy(&buf).into_owned() }
            Err(e) => { st.last_error = e.to_string(); String::new() }
        }
    }
    pub fn read_all(cid: i64) -> String {
        let mut st = rt().lock().unwrap();
        let Some(c) = st.conns.get_mut(&cid) else { return String::new(); };
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop { match c.read(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => out.extend_from_slice(&buf[..n]) } }
        String::from_utf8_lossy(&out).into_owned()
    }
    pub fn write(cid: i64, data: &str) -> i64 {
        let mut st = rt().lock().unwrap();
        let Some(c) = st.conns.get_mut(&cid) else { return -1; };
        match c.write_all(data.as_bytes()) {
            Ok(()) => { let _ = c.flush(); data.len() as i64 }
            Err(e) => { st.last_error = e.to_string(); -1 }
        }
    }
    pub fn close(id: i64) -> bool {
        let mut st = rt().lock().unwrap();
        st.conns.remove(&id).is_some() || st.listeners.remove(&id).is_some()
    }
    pub fn last_error() -> String {
        rt().lock().unwrap().last_error.clone()
    }
    pub fn http_request_raw(method: &str, url: &str, headers_raw: &str, body: &str, insecure: bool) -> Vec<String> {
        let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") { (true, r) }
            else if let Some(r) = url.strip_prefix("http://") { (false, r) }
            else { return vec!["0".into(), "".into(), "".into(), "".into(), format!("invalid URL `{}`", url)]; };
        let (auth, path) = match rest.find('/') { Some(i) => (&rest[..i], &rest[i..]), None => (rest, "/") };
        let def_port: u16 = if is_https { 443 } else { 80 };
        let (host, port) = match auth.rfind(':') {
            Some(c) => (&auth[..c], auth[c + 1..].parse::<u16>().unwrap_or(def_port)),
            None => (auth, def_port),
        };
        let host_hdr = if port == def_port { host.to_string() } else { format!("{}:{}", host, port) };
        let mut wire = format!("{} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: qgo/1.0\r\nConnection: close\r\n", method.to_uppercase(), path, host_hdr);
        let mut has_cl = false;
        for line in headers_raw.lines() {
            let t = line.trim();
            if t.is_empty() { continue; }
            if t.to_ascii_lowercase().starts_with("content-length:") { has_cl = true; }
            wire.push_str(t); wire.push_str("\r\n");
        }
        if !body.is_empty() && !has_cl { wire.push_str(&format!("Content-Length: {}\r\n", body.len())); }
        wire.push_str("\r\n"); wire.push_str(body);

        let raw_bytes: Vec<u8> = if is_https {
            #[cfg(not(unix))]
            {
                let mut cmd = std::process::Command::new("curl.exe");
                cmd.args(["-sS", "-i", "-X", &method.to_uppercase()]);
                if insecure { cmd.arg("-k"); }
                for line in headers_raw.lines() {
                    let t = line.trim();
                    if !t.is_empty() { cmd.args(["-H", t]); }
                }
                if !body.is_empty() { cmd.args(["--data-binary", body]); }
                cmd.arg(url);
                match cmd.output() {
                    Ok(o) => o.stdout,
                    Err(e) => return vec!["0".into(), "".into(), "".into(), "".into(), e.to_string()],
                }
            }
            #[cfg(unix)]
            {
                let tcp = match TcpStream::connect((host, port)) {
                    Ok(s) => s, Err(e) => return vec!["0".into(), "".into(), "".into(), "".into(), e.to_string()],
                };
                let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));
                let mut t = match tls::TlsStream::connect(tcp, host, insecure) {
                    Ok(t) => t, Err(e) => return vec!["0".into(), "".into(), "".into(), "".into(), e],
                };
                if let Err(e) = t.write_all(wire.as_bytes()) { return vec!["0".into(), "".into(), "".into(), "".into(), e.to_string()]; }
                let mut out = Vec::new(); let mut buf = [0u8; 8192];
                loop { match t.read(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => out.extend_from_slice(&buf[..n]) } }
                out
            }
        } else {
            let mut s = match TcpStream::connect((host, port)) {
                Ok(s) => s, Err(e) => return vec!["0".into(), "".into(), "".into(), "".into(), e.to_string()],
            };
            let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
            if let Err(e) = s.write_all(wire.as_bytes()) { return vec!["0".into(), "".into(), "".into(), "".into(), e.to_string()]; }
            let mut out = Vec::new(); let _ = s.read_to_end(&mut out); out
        };

        let split = raw_bytes.windows(4).position(|w| w == b"\r\n\r\n").map(|i| (i, 4usize))
            .or_else(|| raw_bytes.windows(2).position(|w| w == b"\n\n").map(|i| (i, 2usize)));
        let (hb, bb) = match split { Some((i, sep)) => (&raw_bytes[..i], &raw_bytes[i + sep..]), None => (&raw_bytes[..], &[][..]) };
        let hs = String::from_utf8_lossy(hb);
        let mut lines = hs.lines();
        let sl = lines.next().unwrap_or("").trim();
        let mut sp = sl.splitn(3, ' ');
        let _ = sp.next();
        let code = sp.next().unwrap_or("0").to_string();
        let stxt = sp.next().unwrap_or("").trim().to_string();
        let mut hdrs = String::new();
        for l in lines {
            let t = l.trim();
            if !t.is_empty() { hdrs.push_str(t); hdrs.push('\n'); }
        }
        vec![code, stxt, hdrs, String::from_utf8_lossy(bb).into_owned(), String::new()]
    }
}
"#;
