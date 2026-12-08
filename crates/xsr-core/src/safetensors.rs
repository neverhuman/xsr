//! Validating streaming reader and writer for little-endian `F32` and `I8` safetensors files.
//! Directly mirrors JSR's zero-unsafe safetensors parser (`ultra-engine/src/safetensors.rs`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::XsrError;

const MAX_HEADER: usize = 100 << 20;

#[derive(Debug, Clone, Deserialize, Serialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DType {
    F32,
    F16,
    I8,
}

#[derive(Debug, Clone)]
struct Span {
    dtype: DType,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

/// Exact zero-unsafe IEEE-754 binary16 -> binary32 conversion (0-ULP identical across all ISAs).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half -> normalized f32
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFFu32 << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

fn fmt(m: String) -> XsrError {
    XsrError::Format(format!("safetensors: {m}"))
}

fn header_len(first8: [u8; 8], file_len: usize) -> Result<usize, XsrError> {
    let n = usize::try_from(u64::from_le_bytes(first8))
        .map_err(|_| fmt("header length overflows usize".into()))?;
    if n > MAX_HEADER || 8 + n > file_len {
        return Err(fmt(format!("header length {n} out of range")));
    }
    Ok(n)
}

type SpanIndex = BTreeMap<String, Span>;
type MetadataMap = BTreeMap<String, String>;

fn parse_index(header: &[u8], data_len: usize) -> Result<(SpanIndex, MetadataMap), XsrError> {
    let raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(header).map_err(|e| fmt(format!("header JSON: {e}")))?;
    let mut spans = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    let mut order: Vec<(usize, usize, String)> = Vec::new();
    for (name, val) in raw {
        if name == "__metadata__" {
            metadata = serde_json::from_value(val)
                .map_err(|e| fmt(format!("__metadata__ invalid: {e}")))?;
            continue;
        }
        let e: Entry =
            serde_json::from_value(val).map_err(|e| fmt(format!("entry {name}: {e}")))?;
        let (dtype, width) = match e.dtype.as_str() {
            "F32" => (DType::F32, 4usize),
            "F16" => (DType::F16, 2usize),
            "I8" => (DType::I8, 1usize),
            d => return Err(fmt(format!("{name}: unsupported dtype {d}"))),
        };
        let [b, end] = e.data_offsets;
        let numel = e
            .shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| fmt(format!("{name}: shape overflow")))?;
        let want = numel
            .checked_mul(width)
            .ok_or_else(|| fmt(format!("{name}: byte count overflow")))?;
        if b > end || end > data_len || end - b != want {
            return Err(fmt(format!(
                "{name}: offsets [{b}, {end}) do not match {numel} x {width} within {data_len}"
            )));
        }
        order.push((b, end, name.clone()));
        spans.insert(
            name,
            Span {
                dtype,
                shape: e.shape,
                begin: b,
                end,
            },
        );
    }
    order.sort();
    for w in order.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(fmt(format!(
                "overlapping tensors {} and {}",
                w[0].2, w[1].2
            )));
        }
    }
    Ok((spans, metadata))
}

#[derive(Debug)]
pub struct LazyTensors {
    file: RefCell<File>,
    data_start: u64,
    spans: BTreeMap<String, Span>,
    pub metadata: BTreeMap<String, String>,
}

impl LazyTensors {
    pub fn open(path: &Path) -> Result<Self, XsrError> {
        let mut file = File::open(path)?;
        let file_len =
            usize::try_from(file.metadata()?.len()).map_err(|_| fmt("file too large".into()))?;
        if file_len < 8 {
            return Err(fmt("file shorter than 8 bytes".into()));
        }
        let mut first8 = [0u8; 8];
        file.read_exact(&mut first8)?;
        let n = header_len(first8, file_len)?;
        let mut header = vec![0u8; n];
        file.read_exact(&mut header)?;
        let (spans, metadata) = parse_index(&header, file_len - 8 - n)?;
        Ok(Self {
            file: RefCell::new(file),
            data_start: 8 + n as u64,
            spans,
            metadata,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.spans.contains_key(name)
    }

    pub fn is_i8(&self, name: &str) -> bool {
        self.spans.get(name).is_some_and(|s| s.dtype == DType::I8)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.spans.get(name).map(|s| s.shape.as_slice())
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.spans.keys().map(String::as_str)
    }

    fn seek_checked(
        &self,
        name: &str,
        shape: &[usize],
        want_i8: bool,
    ) -> Result<(DType, usize, usize), XsrError> {
        let sp = self
            .spans
            .get(name)
            .ok_or_else(|| XsrError::Format(format!("missing tensor {name}")))?;
        let dtype_ok = if want_i8 {
            sp.dtype == DType::I8
        } else {
            matches!(sp.dtype, DType::F32 | DType::F16)
        };
        if !dtype_ok || sp.shape != shape {
            return Err(XsrError::Shape(format!(
                "{name}: got {:?} ({:?}), expected {shape:?} ({})",
                sp.shape,
                sp.dtype,
                if want_i8 { "I8" } else { "F32/F16" }
            )));
        }
        Ok((sp.dtype, sp.begin, sp.end - sp.begin))
    }

    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, XsrError> {
        let (dtype, begin, nbytes) = self.seek_checked(name, shape, false)?;
        let elem_bytes = if dtype == DType::F16 { 2 } else { 4 };
        let mut out = Vec::with_capacity(nbytes / elem_bytes);
        let mut f = self.file.borrow_mut();
        f.seek(SeekFrom::Start(self.data_start + begin as u64))?;
        let mut buf = [0u8; 65_536];
        let mut rem = nbytes;
        while rem > 0 {
            let take = rem.min(buf.len());
            f.read_exact(&mut buf[..take])?;
            if dtype == DType::F16 {
                for c in buf[..take].chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
            } else {
                for c in buf[..take].chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            rem -= take;
        }
        Ok(out)
    }

    pub fn f32_any(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), XsrError> {
        let shape = self
            .shape(name)
            .ok_or_else(|| XsrError::Format(format!("missing tensor {name}")))?
            .to_vec();
        let data = self.f32(name, &shape)?;
        Ok((shape, data))
    }

    pub fn i8(&self, name: &str, shape: &[usize]) -> Result<Vec<i8>, XsrError> {
        let (_dt, begin, nbytes) = self.seek_checked(name, shape, true)?;
        let mut out = Vec::with_capacity(nbytes);
        let mut f = self.file.borrow_mut();
        f.seek(SeekFrom::Start(self.data_start + begin as u64))?;
        let mut buf = [0u8; 65_536];
        let mut rem = nbytes;
        while rem > 0 {
            let take = rem.min(buf.len());
            f.read_exact(&mut buf[..take])?;
            out.extend(buf[..take].iter().map(|&v| v as i8));
            rem -= take;
        }
        Ok(out)
    }
}

/// Owned tensor payload for writing safetensors bundles (used by `prepare-int8`).
pub enum OwnedTensor {
    F32(Vec<usize>, Vec<f32>),
    I8(Vec<usize>, Vec<i8>),
}

pub fn write_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, OwnedTensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<(), XsrError> {
    let mut header_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    if !metadata.is_empty() {
        header_map.insert(
            "__metadata__".into(),
            serde_json::to_value(metadata).map_err(|e| fmt(e.to_string()))?,
        );
    }
    let mut off = 0usize;
    for (name, t) in tensors {
        let (dtype, shape, nbytes) = match t {
            OwnedTensor::F32(sh, d) => ("F32", sh, d.len() * 4),
            OwnedTensor::I8(sh, d) => ("I8", sh, d.len()),
        };
        let entry = Entry {
            dtype: dtype.into(),
            shape: shape.clone(),
            data_offsets: [off, off + nbytes],
        };
        header_map.insert(
            name.clone(),
            serde_json::to_value(entry).map_err(|e| fmt(e.to_string()))?,
        );
        off += nbytes;
    }
    let header_bytes = serde_json::to_vec(&header_map).map_err(|e| fmt(e.to_string()))?;
    let tmp = path.with_extension("safetensors.tmp");
    let mut f = File::create(&tmp)?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&header_bytes)?;
    for t in tensors.values() {
        match t {
            OwnedTensor::F32(_, d) => {
                let mut buf = Vec::with_capacity(d.len() * 4);
                for &v in d {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                f.write_all(&buf)?;
            }
            OwnedTensor::I8(_, d) => {
                let bytes: Vec<u8> = d.iter().map(|&v| v as u8).collect();
                f.write_all(&bytes)?;
            }
        }
    }
    f.flush()?;
    std::fs::rename(tmp, path)?;
    Ok(())
}
