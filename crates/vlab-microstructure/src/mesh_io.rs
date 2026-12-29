//! Pure-Rust 3D triangle mesh importers for ASCII/Binary STL, Wavefront OBJ, and ASCII/Binary PLY
//! (zero external crates), with automatic vertex deduplication for watertight STL meshes.

use std::{collections::HashMap, path::Path};
use vlab_primitives::error::{Error, Kind};

const MAX_IMPORT_TRIS: usize = 500_000;
const MAX_IMPORT_VERTS: usize = 1_500_000;

/// Imported 3D triangle mesh `(vertices, triangles)`.
pub type TriangleMeshData = (Vec<[f64; 3]>, Vec<[usize; 3]>);

/// Load a 3D triangle mesh from an `.stl`, `.obj`, or `.ply` file, scaling coordinates by
/// `scale_to_m` (e.g. `1e-6` to convert micrometres to metres, or `1.0` if already in metres).
///
/// Automatically deduplicates coincident vertices on STL files so closed STL surfaces satisfy
/// the 2-triangle-per-edge manifold check required by `SpawnRegion::Intra` / `Extra`.
pub fn load_mesh_file(path: &Path, scale_to_m: f64) -> Result<TriangleMeshData, Error> {
    if !scale_to_m.is_finite() || scale_to_m <= 0.0 {
        return Err(Kind::Usage.error("mesh scale_to_m must be finite and > 0"));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| Kind::File.error(format!("failed to read mesh {}: {e}", path.display())))?;
    let ext =
        path.extension().and_then(|s| s.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
    let (mut verts, tris) = match ext.as_str() {
        "stl" => parse_stl(&bytes)?,
        "obj" => {
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| Kind::Usage.error("OBJ mesh file is not valid UTF-8"))?;
            parse_obj(text)?
        }
        "ply" => parse_ply(&bytes)?,
        _ => {
            return Err(Kind::Usage.error(format!(
                "unsupported mesh extension '.{ext}' (expected .stl, .obj, or .ply)"
            )));
        }
    };
    if scale_to_m != 1.0 {
        for v in &mut verts {
            v[0] *= scale_to_m;
            v[1] *= scale_to_m;
            v[2] *= scale_to_m;
        }
    }
    validate_mesh(&verts, &tris)?;
    Ok((verts, tris))
}

fn validate_mesh(verts: &[[f64; 3]], tris: &[[usize; 3]]) -> Result<(), Error> {
    if verts.is_empty() || tris.is_empty() {
        return Err(Kind::Usage.error("mesh contains no vertices or triangles"));
    }
    if tris.len() > MAX_IMPORT_TRIS || verts.len() > MAX_IMPORT_VERTS {
        return Err(Kind::Refused.error(format!(
            "mesh exceeds size cap ({} verts, {} tris; max {MAX_IMPORT_VERTS} / {MAX_IMPORT_TRIS})",
            verts.len(),
            tris.len()
        )));
    }
    if !verts.iter().all(|v| v.iter().all(|c| c.is_finite())) {
        return Err(Kind::Usage.error("mesh contains non-finite vertex coordinates"));
    }
    if tris.iter().any(|&[a, b, c]| a >= verts.len() || b >= verts.len() || c >= verts.len()) {
        return Err(Kind::Usage.error("mesh triangle index out of vertex bounds"));
    }
    Ok(())
}

/// Deduplicate vertices by exact IEEE-754 bit pattern (canonicalizing -0.0 -> +0.0).
fn insert_dedup(
    v: [f64; 3],
    verts: &mut Vec<[f64; 3]>,
    map: &mut HashMap<[u64; 3], usize>,
) -> usize {
    let key = [(v[0] + 0.0).to_bits(), (v[1] + 0.0).to_bits(), (v[2] + 0.0).to_bits()];
    if let Some(&idx) = map.get(&key) {
        idx
    } else {
        let idx = verts.len();
        verts.push(v);
        map.insert(key, idx);
        idx
    }
}

/// Parse either Binary or ASCII STL bytes into deduplicated `(vertices, triangles)`.
pub fn parse_stl(bytes: &[u8]) -> Result<TriangleMeshData, Error> {
    // Check Binary STL first: 80-byte header + u32 triangle count + 50 bytes per triangle.
    if bytes.len() >= 84 {
        let n_tri = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if n_tri > 0 && bytes.len() == 84 + n_tri.saturating_mul(50) {
            if n_tri > MAX_IMPORT_TRIS {
                return Err(Kind::Refused.error("binary STL exceeds 500,000 triangles"));
            }
            let mut verts = Vec::with_capacity(n_tri / 2 + 8);
            let mut tris = Vec::with_capacity(n_tri);
            let mut map = HashMap::with_capacity(n_tri);
            for t in 0..n_tri {
                let base = 84 + t * 50;
                // Bytes 0..12 are normal; vertices are 12..24, 24..36, 36..48
                let mut tri = [0usize; 3];
                for (k, slot) in tri.iter_mut().enumerate() {
                    let o = base + 12 + k * 12;
                    let x = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                        as f64;
                    let y = f32::from_le_bytes([
                        bytes[o + 4],
                        bytes[o + 5],
                        bytes[o + 6],
                        bytes[o + 7],
                    ]) as f64;
                    let z = f32::from_le_bytes([
                        bytes[o + 8],
                        bytes[o + 9],
                        bytes[o + 10],
                        bytes[o + 11],
                    ]) as f64;
                    *slot = insert_dedup([x, y, z], &mut verts, &mut map);
                }
                tris.push(tri);
            }
            validate_mesh(&verts, &tris)?;
            return Ok((verts, tris));
        }
    }

    // Fallback: ASCII STL
    let text = std::str::from_utf8(bytes)
        .map_err(|_| Kind::Usage.error("STL file is neither valid binary STL nor UTF-8 ASCII"))?;
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut map = HashMap::new();
    let mut cur = Vec::with_capacity(3);
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some("vertex") {
            let x: f64 = it
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Kind::Usage.error("malformed ASCII STL vertex x"))?;
            let y: f64 = it
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Kind::Usage.error("malformed ASCII STL vertex y"))?;
            let z: f64 = it
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Kind::Usage.error("malformed ASCII STL vertex z"))?;
            cur.push(insert_dedup([x, y, z], &mut verts, &mut map));
            if cur.len() == 3 {
                tris.push([cur[0], cur[1], cur[2]]);
                cur.clear();
                if tris.len() > MAX_IMPORT_TRIS {
                    return Err(Kind::Refused.error("ASCII STL exceeds 500,000 triangles"));
                }
            }
        }
    }
    validate_mesh(&verts, &tris)?;
    Ok((verts, tris))
}

/// Parse Wavefront `.obj` text (`v x y z` and `f i j k ...` with fan triangulation and negative indices).
pub fn parse_obj(text: &str) -> Result<TriangleMeshData, Error> {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let x: f64 = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Kind::Usage.error("malformed OBJ vertex x"))?;
                let y: f64 = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Kind::Usage.error("malformed OBJ vertex y"))?;
                let z: f64 = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Kind::Usage.error("malformed OBJ vertex z"))?;
                verts.push([x, y, z]);
                if verts.len() > MAX_IMPORT_VERTS {
                    return Err(Kind::Refused.error("OBJ exceeds vertex cap"));
                }
            }
            Some("f") => {
                let mut face = Vec::with_capacity(4);
                for tok in it {
                    let raw = tok.split('/').next().unwrap_or("");
                    let idx: isize = raw
                        .parse()
                        .map_err(|_| Kind::Usage.error("malformed OBJ face vertex index"))?;
                    let v_idx = if idx > 0 {
                        (idx - 1) as usize
                    } else if idx < 0 {
                        let resolved = verts.len() as isize + idx;
                        if resolved < 0 {
                            return Err(Kind::Usage.error("OBJ negative face index out of bounds"));
                        }
                        resolved as usize
                    } else {
                        return Err(Kind::Usage.error("OBJ face index 0 is invalid"));
                    };
                    face.push(v_idx);
                }
                if face.len() >= 3 {
                    for k in 1..(face.len() - 1) {
                        tris.push([face[0], face[k], face[k + 1]]);
                        if tris.len() > MAX_IMPORT_TRIS {
                            return Err(Kind::Refused.error("OBJ exceeds triangle cap"));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    validate_mesh(&verts, &tris)?;
    Ok((verts, tris))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn parse(tok: &str) -> Result<Self, Error> {
        match tok {
            "char" | "int8" => Ok(Self::I8),
            "uchar" | "uint8" => Ok(Self::U8),
            "short" | "int16" => Ok(Self::I16),
            "ushort" | "uint16" => Ok(Self::U16),
            "int" | "int32" => Ok(Self::I32),
            "uint" | "uint32" => Ok(Self::U32),
            "float" | "float32" => Ok(Self::F32),
            "double" | "float64" => Ok(Self::F64),
            _ => Err(Kind::Usage.error(format!("unsupported PLY property type '{tok}'"))),
        }
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn read_le_f64(self, bytes: &[u8], pos: &mut usize) -> Result<f64, Error> {
        let sz = self.size();
        if *pos + sz > bytes.len() {
            return Err(Kind::Usage.error("unexpected EOF reading binary PLY"));
        }
        let s = &bytes[*pos..*pos + sz];
        *pos += sz;
        Ok(match self {
            Self::I8 => (s[0] as i8) as f64,
            Self::U8 => s[0] as f64,
            Self::I16 => i16::from_le_bytes([s[0], s[1]]) as f64,
            Self::U16 => u16::from_le_bytes([s[0], s[1]]) as f64,
            Self::I32 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            Self::U32 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            Self::F32 => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            Self::F64 => f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
        })
    }

    fn read_le_usize(self, bytes: &[u8], pos: &mut usize) -> Result<usize, Error> {
        let v = self.read_le_f64(bytes, pos)?;
        if v < 0.0 || !v.is_finite() {
            return Err(Kind::Usage.error("negative or non-finite PLY index"));
        }
        Ok(v as usize)
    }
}

/// Parse ASCII or `binary_little_endian` Stanford `.ply` mesh bytes into `(vertices, triangles)`.
pub fn parse_ply(bytes: &[u8]) -> Result<TriangleMeshData, Error> {
    // Locate `end_header\n` (or `\r\n`)
    let header_end = bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or_else(|| Kind::Usage.error("PLY missing end_header"))?;
    let mut body_start = header_end + 10;
    if body_start < bytes.len() && bytes[body_start] == b'\r' {
        body_start += 1;
    }
    if body_start < bytes.len() && bytes[body_start] == b'\n' {
        body_start += 1;
    }
    let header = std::str::from_utf8(&bytes[..header_end])
        .map_err(|_| Kind::Usage.error("PLY header is not valid UTF-8"))?;

    let mut is_binary_le = false;
    let mut is_ascii = false;
    let mut n_verts = 0usize;
    let mut n_faces = 0usize;
    let mut section = "";
    let mut v_props: Vec<(PlyType, String)> = Vec::new();
    let mut face_list_types: Option<(PlyType, PlyType)> = None;

    for line in header.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        match toks[0] {
            "format" if toks.len() >= 2 => match toks[1] {
                "ascii" => is_ascii = true,
                "binary_little_endian" => is_binary_le = true,
                other => {
                    return Err(Kind::Usage.error(format!("unsupported PLY format '{other}'")));
                }
            },
            "element" if toks.len() >= 3 => {
                section = toks[1];
                let count: usize =
                    toks[2].parse().map_err(|_| Kind::Usage.error("invalid PLY element count"))?;
                if section == "vertex" {
                    n_verts = count;
                } else if section == "face" {
                    n_faces = count;
                }
            }
            "property" if section == "vertex" && toks.len() >= 3 && toks[1] != "list" => {
                v_props.push((PlyType::parse(toks[1])?, toks[2].to_string()));
            }
            "property" if section == "face" && toks.len() >= 5 && toks[1] == "list" => {
                face_list_types = Some((PlyType::parse(toks[2])?, PlyType::parse(toks[3])?));
            }
            _ => {}
        }
    }
    if (!is_ascii && !is_binary_le) || n_verts == 0 || n_faces == 0 {
        return Err(Kind::Usage.error("invalid or incomplete PLY header"));
    }
    if n_verts > MAX_IMPORT_VERTS || n_faces > MAX_IMPORT_TRIS {
        return Err(Kind::Refused.error("PLY mesh exceeds size cap"));
    }
    let xi = v_props.iter().position(|(_, n)| n == "x").unwrap_or(0);
    let yi = v_props.iter().position(|(_, n)| n == "y").unwrap_or(1);
    let zi = v_props.iter().position(|(_, n)| n == "z").unwrap_or(2);
    if v_props.len() < 3 {
        return Err(Kind::Usage.error("PLY vertex element must define x, y, z"));
    }

    let mut verts = Vec::with_capacity(n_verts);
    let mut tris = Vec::with_capacity(n_faces);

    if is_ascii {
        let body = std::str::from_utf8(&bytes[body_start..])
            .map_err(|_| Kind::Usage.error("ASCII PLY body is not valid UTF-8"))?;
        let mut lines = body.lines().map(str::trim).filter(|l| !l.is_empty());
        for _ in 0..n_verts {
            let line = lines
                .next()
                .ok_or_else(|| Kind::Usage.error("unexpected EOF in ASCII PLY vertices"))?;
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() <= xi.max(yi).max(zi) {
                return Err(Kind::Usage.error("ASCII PLY vertex row too short"));
            }
            let x: f64 = cols[xi].parse().map_err(|_| Kind::Usage.error("invalid PLY vertex x"))?;
            let y: f64 = cols[yi].parse().map_err(|_| Kind::Usage.error("invalid PLY vertex y"))?;
            let z: f64 = cols[zi].parse().map_err(|_| Kind::Usage.error("invalid PLY vertex z"))?;
            verts.push([x, y, z]);
        }
        for _ in 0..n_faces {
            let line = lines
                .next()
                .ok_or_else(|| Kind::Usage.error("unexpected EOF in ASCII PLY faces"))?;
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 4 {
                return Err(Kind::Usage.error("ASCII PLY face row too short"));
            }
            let cnt: usize =
                cols[0].parse().map_err(|_| Kind::Usage.error("invalid PLY face count"))?;
            if cnt < 3 || cols.len() < cnt + 1 {
                return Err(Kind::Usage.error("ASCII PLY face has invalid vertex count"));
            }
            let mut face = Vec::with_capacity(cnt);
            for c in &cols[1..=cnt] {
                face.push(c.parse::<usize>().map_err(|_| Kind::Usage.error("invalid PLY index"))?);
            }
            for k in 1..(face.len() - 1) {
                tris.push([face[0], face[k], face[k + 1]]);
            }
        }
    } else {
        let (cnt_ty, idx_ty) = face_list_types
            .ok_or_else(|| Kind::Usage.error("binary PLY missing face list property"))?;
        let mut pos = body_start;
        for _ in 0..n_verts {
            let mut v = [0.0; 3];
            for (pi, (ty, _)) in v_props.iter().enumerate() {
                let val = ty.read_le_f64(bytes, &mut pos)?;
                if pi == xi {
                    v[0] = val;
                } else if pi == yi {
                    v[1] = val;
                } else if pi == zi {
                    v[2] = val;
                }
            }
            verts.push(v);
        }
        for _ in 0..n_faces {
            let cnt = cnt_ty.read_le_usize(bytes, &mut pos)?;
            if !(3..=64).contains(&cnt) {
                return Err(Kind::Usage.error("invalid binary PLY face polygon size"));
            }
            let mut face = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                face.push(idx_ty.read_le_usize(bytes, &mut pos)?);
            }
            for k in 1..(face.len() - 1) {
                tris.push([face[0], face[k], face[k + 1]]);
            }
        }
    }

    validate_mesh(&verts, &tris)?;
    Ok((verts, tris))
}
