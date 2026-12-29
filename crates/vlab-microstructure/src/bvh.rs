use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{cross3, dot3, scale3, sub3};

const MAX_MESH_TRIS: usize = 500_000;

struct TriData {
    v0: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    normal: [f64; 3],
}

/// Build-only triangle metadata stripped before storing runtime `TriData` (96 B vs 168 B).
struct TriBuild {
    tri: TriData,
    centroid: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
}

#[derive(Clone, Copy)]
struct BvhNode {
    min: [f64; 3],
    max: [f64; 3],
    first: u32,
    count: u32,
}

/// Flat bounding volume hierarchy for arbitrary 3D triangle meshes with zero-allocation iterative
/// ray-segment intersection (Möller-Trumbore).
pub(super) struct MeshBvh {
    tris: Vec<TriData>,
    nodes: Vec<BvhNode>,
    pub(super) bounds: [[f64; 3]; 2],
}

impl MeshBvh {
    pub(super) fn build(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> Result<Self, Error> {
        if vertices.is_empty() || triangles.is_empty() {
            return Err(Kind::Usage.error("triangle mesh must have vertices and triangles"));
        }
        if triangles.len() > MAX_MESH_TRIS || vertices.len() > MAX_MESH_TRIS * 3 {
            return Err(
                Kind::Usage.error(format!("triangle mesh exceeds {MAX_MESH_TRIS} triangles"))
            );
        }
        if !vertices.iter().all(|v| v.iter().all(|c| c.is_finite())) {
            return Err(Kind::Usage.error("triangle mesh vertices must be finite"));
        }
        let mut build_tris = Vec::with_capacity(triangles.len());
        let mut gmin = [f64::INFINITY; 3];
        let mut gmax = [f64::NEG_INFINITY; 3];
        for &[i0, i1, i2] in triangles {
            if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
                return Err(Kind::Usage.error("triangle index out of vertex bounds"));
            }
            let (v0, v1, v2) = (vertices[i0], vertices[i1], vertices[i2]);
            let e1 = sub3(v1, v0);
            let e2 = sub3(v2, v0);
            let n_raw = cross3(e1, e2);
            let area2 = dot3(n_raw, n_raw).sqrt();
            if area2 < 1e-24 {
                continue;
            }
            let normal = scale3(n_raw, 1.0 / area2);
            let min = [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ];
            let max = [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ];
            let centroid = [
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0,
            ];
            for k in 0..3 {
                gmin[k] = gmin[k].min(min[k]);
                gmax[k] = gmax[k].max(max[k]);
            }
            build_tris.push(TriBuild { tri: TriData { v0, e1, e2, normal }, centroid, min, max });
        }
        if build_tris.is_empty() {
            return Err(Kind::Usage.error("triangle mesh has no non-degenerate triangles"));
        }
        let mut nodes = Vec::with_capacity(build_tris.len() * 2);
        nodes.push(BvhNode { min: gmin, max: gmax, first: 0, count: build_tris.len() as u32 });
        Self::subdivide(&mut build_tris, &mut nodes, 0);
        let tris = build_tris.into_iter().map(|b| b.tri).collect();
        Ok(Self { tris, nodes, bounds: [gmin, gmax] })
    }

    fn subdivide(tris: &mut [TriBuild], nodes: &mut Vec<BvhNode>, idx: usize) {
        let node = nodes[idx];
        let count = node.count as usize;
        if count <= 4 {
            return;
        }
        let first = node.first as usize;
        let slice = &mut tris[first..first + count];
        let ext = [node.max[0] - node.min[0], node.max[1] - node.min[1], node.max[2] - node.min[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid = count / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));

        let bounds_of = |s: &[TriBuild]| {
            let mut mn = [f64::INFINITY; 3];
            let mut mx = [f64::NEG_INFINITY; 3];
            for t in s {
                for k in 0..3 {
                    mn[k] = mn[k].min(t.min[k]);
                    mx[k] = mx[k].max(t.max[k]);
                }
            }
            (mn, mx)
        };
        let (lmin, lmax) = bounds_of(&slice[..mid]);
        let (rmin, rmax) = bounds_of(&slice[mid..]);
        let left_idx = nodes.len();
        nodes.push(BvhNode { min: lmin, max: lmax, first: first as u32, count: mid as u32 });
        nodes.push(BvhNode {
            min: rmin,
            max: rmax,
            first: (first + mid) as u32,
            count: (count - mid) as u32,
        });
        nodes[idx].first = left_idx as u32;
        nodes[idx].count = 0;
        Self::subdivide(tris, nodes, left_idx);
        Self::subdivide(tris, nodes, left_idx + 1);
    }

    /// Pack the flat BVH nodes and triangle buffers for Apple Silicon Metal GPU traversal.
    pub(super) fn pack_gpu(&self) -> (Vec<vlab_metal::GpuBvhNodeC>, Vec<vlab_metal::GpuTriC>) {
        let nodes = self
            .nodes
            .iter()
            .map(|n| vlab_metal::GpuBvhNodeC {
                bmin_first: [
                    n.min[0] as f32,
                    n.min[1] as f32,
                    n.min[2] as f32,
                    f32::from_bits(n.first),
                ],
                bmax_count: [
                    n.max[0] as f32,
                    n.max[1] as f32,
                    n.max[2] as f32,
                    f32::from_bits(n.count),
                ],
            })
            .collect();
        let tris = self
            .tris
            .iter()
            .map(|t| vlab_metal::GpuTriC {
                v0: [t.v0[0] as f32, t.v0[1] as f32, t.v0[2] as f32, 0.0],
                e1: [t.e1[0] as f32, t.e1[1] as f32, t.e1[2] as f32, 0.0],
                e2: [t.e2[0] as f32, t.e2[1] as f32, t.e2[2] as f32, 0.0],
                normal: [t.normal[0] as f32, t.normal[1] as f32, t.normal[2] as f32, 0.0],
            })
            .collect();
        (nodes, tris)
    }

    /// Whether a ray from `p` meets the surface an odd number of times; the majority of three
    /// directions decides, should one of them graze an edge.
    pub(super) fn contains(&self, p: [f64; 3]) -> bool {
        let [lo, hi] = self.bounds;
        if (0..3).any(|k| p[k] < lo[k] || p[k] > hi[k]) {
            return false;
        }
        let length = 2.0 * dot3(sub3(hi, lo), sub3(hi, lo)).sqrt();
        let odd = |dir: [f64; 3]| {
            let (mut t, mut hits) = (0.0, 0_usize);
            while let Some((next, _)) = self.intersect_segment(p, scale3(dir, length), t, 1.0) {
                // Triangles that share the edge or corner that is hit count once.
                t = next + 1e-12;
                hits += 1;
            }
            hits % 2 == 1
        };
        let votes =
            [[0.531, 0.619, 0.578], [-0.713, 0.402, 0.574], [0.267, -0.823, 0.501]].map(odd);
        votes.iter().filter(|&&v| v).count() >= 2
    }

    /// Find closest ray-triangle hit along segment `orig + t * dir` for `t in (t_min, t_max]`.
    #[inline]
    pub(super) fn intersect_segment(
        &self,
        orig: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        mut t_max: f64,
    ) -> Option<(f64, [f64; 3])> {
        let inv_dir = [
            if dir[0].abs() > 1e-30 { 1.0 / dir[0] } else { f64::INFINITY },
            if dir[1].abs() > 1e-30 { 1.0 / dir[1] } else { f64::INFINITY },
            if dir[2].abs() > 1e-30 { 1.0 / dir[2] } else { f64::INFINITY },
        ];
        let root = &self.nodes[0];
        let root_t = aabb_hit(orig, inv_dir, root.min, root.max, t_min, t_max)?;
        let mut stack = [(0u32, root_t); 64];
        let mut sp = 1usize;
        let mut overflow: Vec<(u32, f64)> = Vec::new();
        let mut best: Option<(f64, [f64; 3])> = None;

        while sp > 0 || !overflow.is_empty() {
            let (node_idx, entry_t) = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                stack[sp]
            };
            if entry_t > t_max {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    if let Some(t) = moller_trumbore(orig, dir, tri, t_min, t_max) {
                        t_max = t;
                        best = Some((t, tri.normal));
                    }
                }
            } else {
                let l_idx = node.first;
                let r_idx = node.first + 1;
                let ln = &self.nodes[l_idx as usize];
                let rn = &self.nodes[r_idx as usize];
                let l_hit = aabb_hit(orig, inv_dir, ln.min, ln.max, t_min, t_max);
                let r_hit = aabb_hit(orig, inv_dir, rn.min, rn.max, t_min, t_max);
                let mut push = |item: (u32, f64)| {
                    if sp < stack.len() {
                        stack[sp] = item;
                        sp += 1;
                    } else {
                        overflow.push(item);
                    }
                };
                match (l_hit, r_hit) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so the nearer child is visited first and
                        // tightens `t_max` before testing the farther subtree.
                        if tl <= tr {
                            push((r_idx, tr));
                            push((l_idx, tl));
                        } else {
                            push((l_idx, tl));
                            push((r_idx, tr));
                        }
                    }
                    (Some(tl), None) => push((l_idx, tl)),
                    (None, Some(tr)) => push((r_idx, tr)),
                    (None, None) => {}
                }
            }
        }
        best
    }
}

#[inline(always)]
fn aabb_hit(
    orig: [f64; 3],
    inv_dir: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
    mut tmin: f64,
    mut tmax: f64,
) -> Option<f64> {
    for k in 0..3 {
        if inv_dir[k].is_infinite() {
            if orig[k] < bmin[k] || orig[k] > bmax[k] {
                return None;
            }
            continue;
        }
        let t0 = (bmin[k] - orig[k]) * inv_dir[k];
        let t1 = (bmax[k] - orig[k]) * inv_dir[k];
        let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        tmin = tmin.max(lo);
        tmax = tmax.min(hi);
        if tmax < tmin {
            return None;
        }
    }
    Some(tmin)
}

#[inline(always)]
fn moller_trumbore(
    orig: [f64; 3],
    dir: [f64; 3],
    tri: &TriData,
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    let p = cross3(dir, tri.e2);
    let det = dot3(tri.e1, p);
    if det == 0.0 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = sub3(orig, tri.v0);
    let u = dot3(s, p) * inv_det;
    if !(-1e-9..=1.0 + 1e-9).contains(&u) {
        return None;
    }
    let q = cross3(s, tri.e1);
    let v = dot3(dir, q) * inv_det;
    if v < -1e-9 || u + v > 1.0 + 1e-9 {
        return None;
    }
    let t = dot3(tri.e2, q) * inv_det;
    if t > t_min && t <= t_max { Some(t) } else { None }
}
