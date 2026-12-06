//! Laws 8 & 10 — Air-gapped host↔guest RPC over AF_VSOCK.
//!
//! Wire format: a 4-byte big-endian length prefix followed by a UTF-8 JSON body.
//! Frames above `MAX_FRAME_BYTES` are rejected before any allocation, so a hostile
//! guest cannot make the host allocate unbounded memory. The framing is generic
//! over `Read + Write`, so it is exercised in tests over Unix socket pairs; the real
//! `AF_VSOCK` connector (`VsockStream::connect`) needs a host with `vhost_vsock`
//! and a running microVM, which a plain container does not have.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, Read, Write};

pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RpcRequest {
    pub request_id: u64,
    pub method: String,
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RpcResponse {
    pub request_id: u64,
    pub ok: bool,
    pub result: Value,
    pub error: Option<String>,
}

pub fn encode_frame(body: &[u8]) -> io::Result<Vec<u8>> {
    if body.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("frame of {} bytes exceeds limit {}", body.len(), MAX_FRAME_BYTES)));
    }
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

/// Decodes one frame from the front of `buf`. Returns `Ok(None)` if more bytes are needed,
/// or `Ok(Some((body, consumed)))`.
pub fn decode_frame(buf: &[u8]) -> io::Result<Option<(Vec<u8>, usize)>> {
    if buf.len() < 4 {
        return Ok(None);
    }
    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("declared frame length {} exceeds limit", len)));
    }
    if buf.len() < 4 + len {
        return Ok(None);
    }
    Ok(Some((buf[4..4 + len].to_vec(), 4 + len)))
}

pub fn write_frame<W: Write>(w: &mut W, body: &[u8]) -> io::Result<()> {
    w.write_all(&encode_frame(body)?)?;
    w.flush()
}

pub fn read_frame<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let mut hdr = [0u8; 4];
    r.read_exact(&mut hdr)?;
    let len = u32::from_be_bytes(hdr) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("declared frame length {} exceeds limit", len)));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(body)
}

/// Request/response client over any byte stream (vsock in production).
pub struct VsockRpcClient<S: Read + Write> {
    stream: S,
    next_id: u64,
}

impl<S: Read + Write> VsockRpcClient<S> {
    pub fn new(stream: S) -> Self {
        Self { stream, next_id: 1 }
    }

    pub fn call(&mut self, method: &str, params: Value) -> io::Result<RpcResponse> {
        let req = RpcRequest { request_id: self.next_id, method: method.into(), params };
        self.next_id += 1;
        let body = serde_json::to_vec(&req).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_frame(&mut self.stream, &body)?;
        let resp: RpcResponse = serde_json::from_slice(&read_frame(&mut self.stream)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if resp.request_id != req.request_id {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("response id {} != request id {}", resp.request_id, req.request_id)));
        }
        Ok(resp)
    }
}

/// Serves exactly one request on `stream` with `handler` (guest-agent side).
pub fn serve_one<S: Read + Write, F: FnOnce(&RpcRequest) -> Result<Value, String>>(stream: &mut S, handler: F) -> io::Result<()> {
    let req: RpcRequest = serde_json::from_slice(&read_frame(stream)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let resp = match handler(&req) {
        Ok(result) => RpcResponse { request_id: req.request_id, ok: true, result, error: None },
        Err(e) => RpcResponse { request_id: req.request_id, ok: false, result: Value::Null, error: Some(e) },
    };
    write_frame(stream, &serde_json::to_vec(&resp).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?)
}

/// A raw `AF_VSOCK` stream socket (Linux only).
#[cfg(target_os = "linux")]
pub struct VsockStream {
    fd: std::os::fd::OwnedFd,
}

#[cfg(target_os = "linux")]
impl VsockStream {
    pub fn connect(cid: u32, port: u32) -> io::Result<Self> {
        use std::os::fd::FromRawFd;
        // SAFETY: socket/connect are plain syscalls; the fd is owned immediately on success.
        unsafe {
            let fd = libc::socket(libc::AF_VSOCK, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let owned = std::os::fd::OwnedFd::from_raw_fd(fd);
            let mut addr: libc::sockaddr_vm = std::mem::zeroed();
            addr.svm_family = libc::AF_VSOCK as libc::sa_family_t;
            addr.svm_cid = cid;
            addr.svm_port = port;
            let rc = libc::connect(fd, &addr as *const libc::sockaddr_vm as *const libc::sockaddr, std::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t);
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { fd: owned })
        }
    }
}

#[cfg(target_os = "linux")]
impl Read for VsockStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::fd::AsRawFd;
        let n = unsafe { libc::read(self.fd.as_raw_fd(), buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n < 0 { Err(io::Error::last_os_error()) } else { Ok(n as usize) }
    }
}

#[cfg(target_os = "linux")]
impl Write for VsockStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        use std::os::fd::AsRawFd;
        let n = unsafe { libc::write(self.fd.as_raw_fd(), buf.as_ptr() as *const libc::c_void, buf.len()) };
        if n < 0 { Err(io::Error::last_os_error()) } else { Ok(n as usize) }
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::os::unix::net::UnixStream;

    #[test]
    fn frame_roundtrip_and_partial_reads() {
        let f = encode_frame(b"hello").unwrap();
        assert_eq!(&f[..4], &[0, 0, 0, 5]);
        assert_eq!(decode_frame(&f[..6]).unwrap(), None);
        assert_eq!(decode_frame(&f).unwrap(), Some((b"hello".to_vec(), 9)));
    }

    #[test]
    fn oversized_frames_rejected() {
        assert!(encode_frame(&vec![0u8; MAX_FRAME_BYTES + 1]).is_err());
        let hdr = ((MAX_FRAME_BYTES + 1) as u32).to_be_bytes();
        assert!(decode_frame(&hdr).is_err());
        assert!(read_frame(&mut &hdr[..]).is_err());
    }

    #[test]
    fn rpc_over_socketpair() {
        let (host, mut guest) = UnixStream::pair().unwrap();
        let guest_thread = std::thread::spawn(move || {
            serve_one(&mut guest, |req| {
                assert_eq!(req.method, "exec");
                let a = req.params["a"].as_i64().ok_or("missing a")?;
                Ok(json!({"double": a * 2}))
            })
            .unwrap();
        });
        let mut client = VsockRpcClient::new(host);
        let resp = client.call("exec", json!({"a": 21})).unwrap();
        guest_thread.join().unwrap();
        assert!(resp.ok);
        assert_eq!(resp.result, json!({"double": 42}));
        assert_eq!(resp.request_id, 1);
    }

    #[test]
    fn vsock_connect_fails_cleanly_without_hypervisor() {
        // CID 3 with no microVM running: must be an error, never a panic or hang.
        assert!(VsockStream::connect(3, 52_000).is_err());
    }
}
