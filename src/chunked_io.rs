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

/// JXL signature box, ftyp box and jxll level box, as in
/// `wrap_jxl_container`.
pub(crate) fn write_container_preamble<W: std::io::Write>(
    out: &mut W,
    level: u8,
) -> Result<(), EncodeError> {
    out.write_all(&[
        0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ])
    .map_err(io_err)?;
    out.write_all(&[
        0, 0, 0, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0, 0, 0, 0, b'j', b'x',
        b'l', b' ',
    ])
    .map_err(io_err)?;
    out.write_all(&[0, 0, 0, 0x09, b'j', b'x', b'l', b'l', level])
        .map_err(io_err)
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
