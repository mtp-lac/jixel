//! Container box writers shared by the chunked (band-streamed) encoders.
//!
//! Chunked output is a JXL container whose codestream is carried in
//! `jxlp` boxes, one per chunk, in physical counter order (decoders
//! require it): chunk 0 is the header, chunk 1 the TOC sizes, chunks
//! 2.. the sections in codestream order.

use crate::util::EncodeError;

pub(crate) fn io_err(e: std::io::Error) -> EncodeError {
    EncodeError::Io(e.to_string())
}

/// Writes one ISOBMFF box with the given type and payload.
pub(crate) fn write_box<W: std::io::Write>(
    out: &mut W,
    kind: &[u8; 4],
    contents: &[u8],
) -> Result<(), EncodeError> {
    let size = 8u64 + contents.len() as u64;
    if size <= u32::MAX as u64 {
        out.write_all(&(size as u32).to_be_bytes())
            .map_err(io_err)?;
        out.write_all(kind).map_err(io_err)?;
    } else {
        out.write_all(&1u32.to_be_bytes()).map_err(io_err)?;
        out.write_all(kind).map_err(io_err)?;
        out.write_all(&(size + 8).to_be_bytes()).map_err(io_err)?;
    }
    out.write_all(contents).map_err(io_err)
}

/// Writes one `jxlp` codestream chunk. `last` marks the codestream's
/// final chunk in the counter's high bit.
pub(crate) fn write_jxlp<W: std::io::Write>(
    out: &mut W,
    counter: u32,
    last: bool,
    payload: &[u8],
) -> Result<(), EncodeError> {
    let size = 8u64 + 4 + payload.len() as u64;
    if size <= u32::MAX as u64 {
        out.write_all(&(size as u32).to_be_bytes())
            .map_err(io_err)?;
        out.write_all(b"jxlp").map_err(io_err)?;
    } else {
        out.write_all(&1u32.to_be_bytes()).map_err(io_err)?;
        out.write_all(b"jxlp").map_err(io_err)?;
        out.write_all(&(size + 8).to_be_bytes()).map_err(io_err)?;
    }
    let counter = counter | if last { 0x8000_0000 } else { 0 };
    out.write_all(&counter.to_be_bytes()).map_err(io_err)?;
    out.write_all(payload).map_err(io_err)
}
