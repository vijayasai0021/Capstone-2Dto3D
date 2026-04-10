"""
mesh_compare.py — Complete Mesh Quality Metrics
================================================
Computes all standard 3D reconstruction evaluation metrics:
  1. Chamfer Distance       (surface deviation, lower=better)
  2. Hausdorff Distance     (worst-case deviation, lower=better)
  3. F-score @ 1%           (precision/recall balance, higher=better)
  4. Normal Consistency     (surface orientation agreement, higher=better)
  5. Depth Error (MAE)      (rendered depth map difference, lower=better)
  6. Watertightness         (hole count, lower=better)
  7. Surface Smoothness     (dihedral angle variance, lower=better)
  8. Face Quality           (aspect ratio, lower=better)
  9. Component Count        (fragmentation, lower=better)

Usage:
    python D:/Projects/mesh_compare.py \
        --original D:/Projects/nerf2mesh/output/chair_stage0/mesh_stage0/mesh_0.ply \
        --hybrid   D:/Projects/hybrid_output/hybrid_v2.ply
"""

import argparse, sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from collections import defaultdict


def get_args():
    p = argparse.ArgumentParser("Complete Mesh Metrics")
    p.add_argument("--original",  required=True)
    p.add_argument("--hybrid",    required=True)
    p.add_argument("--n_samples", type=int, default=50000,
                   help="Points sampled for distance metrics (default 50000)")
    p.add_argument("--depth_views", type=int, default=8,
                   help="Number of depth views for depth error (default 8)")
    p.add_argument("--depth_size",  type=int, default=256,
                   help="Depth render resolution (default 256)")
    return p.parse_args()


def load(path, name):
    print(f"  Loading {name} ...", end=" ", flush=True)
    m = trimesh.load(path, force="mesh")
    print(f"{len(m.vertices):,} verts  {len(m.faces):,} faces")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# METRIC 1 + 2: Chamfer + Hausdorff
# ─────────────────────────────────────────────────────────────────────────────

def chamfer_hausdorff(mesh_a, mesh_b, n):
    pa, _ = trimesh.sample.sample_surface(mesh_a, n)
    pb, _ = trimesh.sample.sample_surface(mesh_b, n)
    da, _ = cKDTree(pb).query(pa, k=1)
    db, _ = cKDTree(pa).query(pb, k=1)
    chamfer   = float((np.mean(da) + np.mean(db)) / 2)
    hausdorff = float(max(np.max(da), np.max(db)))
    return chamfer, hausdorff, pa, pb, da, db


# ─────────────────────────────────────────────────────────────────────────────
# METRIC 3: F-score
# ─────────────────────────────────────────────────────────────────────────────

def fscore(da, db, threshold):
    """
    da: distances from mesh_a points to mesh_b
    db: distances from mesh_b points to mesh_a
    threshold: max allowed distance to count as a match
    """
    precision = float(np.mean(da < threshold))
    recall    = float(np.mean(db < threshold))
    f         = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f


# ─────────────────────────────────────────────────────────────────────────────
# METRIC 4: Normal Consistency
# ─────────────────────────────────────────────────────────────────────────────

def normal_consistency(mesh_a, mesh_b, n):
    """
    Sample points + normals from both meshes.
    For each point in A, find nearest in B, measure normal agreement.
    Returns mean absolute dot product (1.0 = perfect consistency).
    """
    pa, fi_a = trimesh.sample.sample_surface(mesh_a, n)
    pb, fi_b = trimesh.sample.sample_surface(mesh_b, n)
    na = mesh_a.face_normals[fi_a]
    nb = mesh_b.face_normals[fi_b]

    _, idx = cKDTree(pb).query(pa, k=1)
    dot    = np.abs(np.sum(na * nb[idx], axis=1))
    return float(np.mean(dot)), float(np.std(dot))


# ─────────────────────────────────────────────────────────────────────────────
# METRIC 5: Depth Error
# ─────────────────────────────────────────────────────────────────────────────

def render_depth_map(mesh, W, H, azim_deg, elev_deg=20):
    """Render a depth map of mesh from a given viewpoint using numpy rasterizer."""
    azim = np.radians(azim_deg)
    elev = np.radians(elev_deg)
    eye  = np.array([
        np.cos(elev)*np.sin(azim),
        np.sin(elev),
        np.cos(elev)*np.cos(azim)
    ]) * 3.0

    fwd   = -eye / np.linalg.norm(eye)
    right = np.cross([0,1,0], fwd); right /= (np.linalg.norm(right) + 1e-8)
    up    = np.cross(fwd, right)
    V     = np.array([right, up, -fwd])

    v  = mesh.vertices.astype(np.float64)
    v -= v.mean(axis=0)
    s  = np.abs(v).max()
    if s > 0: v /= s

    vv  = (v - eye) @ V.T
    vis = vv[:, 2] < -0.1

    if vis.sum() > 2:
        px_t = vv[vis, 0] / (-vv[vis, 2] + 1e-8)
        py_t = vv[vis, 1] / (-vv[vis, 2] + 1e-8)
        half  = max(np.abs(px_t).max(), np.abs(py_t).max())
        focal = (W/2) * 0.86 / (half + 1e-8)
    else:
        focal = H * 1.1

    px = vv[:, 0] / (-vv[:, 2] + 1e-8) * focal + W/2
    py = -vv[:, 1] / (-vv[:, 2] + 1e-8) * focal + H/2
    pz = vv[:, 2]

    faces = mesh.faces
    i0,i1,i2 = faces[:,0], faces[:,1], faces[:,2]
    x0,y0,z0 = px[i0], py[i0], pz[i0]
    x1,y1,z1 = px[i1], py[i1], pz[i1]
    x2,y2,z2 = px[i2], py[i2], pz[i2]
    z_avg = (z0+z1+z2)/3

    xmn = np.minimum(np.minimum(x0,x1),x2)
    xmx = np.maximum(np.maximum(x0,x1),x2)
    ymn = np.minimum(np.minimum(y0,y1),y2)
    ymx = np.maximum(np.maximum(y0,y1),y2)
    valid = (z_avg<-0.05)&(xmx>0)&(xmn<W)&(ymx>0)&(ymn<H)
    fi_s  = np.where(valid)[0][np.argsort(-z_avg[np.where(valid)[0]])]

    depth = np.zeros((H, W), dtype=np.float32)
    zbuf  = np.full((H, W), np.inf)

    for fi in fi_s:
        bx0=max(0,int(xmn[fi])); bx1=min(W,int(xmx[fi])+1)
        by0=max(0,int(ymn[fi])); by1=min(H,int(ymx[fi])+1)
        if bx0>=bx1 or by0>=by1: continue
        ax,ay = x0[fi],y0[fi]; bx_,by_ = x1[fi],y1[fi]; cx_,cy_ = x2[fi],y2[fi]
        az,bz,cz = z0[fi],z1[fi],z2[fi]
        ys,xs = np.mgrid[by0:by1, bx0:bx1]
        denom = (by_-cy_)*(ax-cx_) + (cx_-bx_)*(ay-cy_)
        if abs(denom)<1e-8: continue
        w0 = ((by_-cy_)*(xs-cx_) + (cx_-bx_)*(ys-cy_)) / denom
        w1 = ((cy_-ay)*(xs-cx_) + (ax-cx_)*(ys-cy_)) / denom
        w2 = 1-w0-w1
        inside = (w0>=-1e-4)&(w1>=-1e-4)&(w2>=-1e-4)
        z = w0*az + w1*bz + w2*cz
        mask = inside & (z < zbuf[by0:by1, bx0:bx1])
        if not mask.any(): continue
        zbuf[by0:by1,bx0:bx1][mask] = z[mask]
        depth[by0:by1,bx0:bx1][mask] = -z[mask]

    return depth


def depth_error(mesh_a, mesh_b, n_views, size):
    """
    Render both meshes from N viewpoints.
    Compute Mean Absolute Error on overlapping depth pixels.
    """
    mae_list  = []
    rmse_list = []

    for i in range(n_views):
        azim  = (i / n_views) * 360
        da    = render_depth_map(mesh_a, size, size, azim)
        db    = render_depth_map(mesh_b, size, size, azim)
        valid = (da > 0) & (db > 0)
        if valid.sum() > 10:
            diff = np.abs(da[valid] - db[valid])
            mae_list.append(float(np.mean(diff)))
            rmse_list.append(float(np.sqrt(np.mean(diff**2))))

    if mae_list:
        return float(np.mean(mae_list)), float(np.mean(rmse_list))
    return 0.0, 0.0


# ─────────────────────────────────────────────────────────────────────────────
# METRICS 6-9: Mesh quality (from existing mesh_compare)
# ─────────────────────────────────────────────────────────────────────────────

def count_holes(mesh):
    ec = defaultdict(int)
    for f in mesh.faces:
        for a,b in [(f[0],f[1]),(f[1],f[2]),(f[2],f[0])]:
            ec[(min(a,b),max(a,b))] += 1
    boundary = [k for k,v in ec.items() if v==1]
    adj = defaultdict(set)
    for a,b in boundary: adj[a].add(b); adj[b].add(a)
    visited=set(); loops=[]
    for s in list(adj.keys()):
        if s in visited: continue
        l=[]; c=s
        while c not in visited:
            visited.add(c); l.append(c)
            nb=[n for n in adj[c] if n not in visited]
            if not nb: break
            c=nb[0]
        if len(l)>=3: loops.append(l)
    return len(loops), len(boundary)


def smoothness(mesh):
    try:
        adj,_ = trimesh.graph.face_adjacency(mesh=mesh, return_edges=True)
        dot   = np.clip(np.sum(mesh.face_normals[adj[:,0]]*
                               mesh.face_normals[adj[:,1]],axis=1),-1,1)
        ang   = np.degrees(np.arccos(dot))
        return float(np.mean(ang)), float(np.std(ang))
    except:
        return 0., 0.


def face_quality(mesh):
    v,f = mesh.vertices, mesh.faces
    v0,v1,v2 = v[f[:,0]],v[f[:,1]],v[f[:,2]]
    e0=np.linalg.norm(v1-v0,axis=1)
    e1=np.linalg.norm(v2-v1,axis=1)
    e2=np.linalg.norm(v0-v2,axis=1)
    mx=np.maximum(np.maximum(e0,e1),e2)
    mn=np.minimum(np.minimum(e0,e1),e2)
    ar=mx/(mn+1e-8)
    return float(np.mean(ar)), float(np.median(ar)), int(np.sum(mn<1e-6))


def component_count(mesh):
    try:
        return len(trimesh.graph.connected_components(
            trimesh.graph.face_adjacency(mesh.faces), min_len=1))
    except:
        return 1


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    print("\nLoading meshes ...")
    orig = load(args.original, "Original (nerf2mesh explicit)")
    hybr = load(args.hybrid,   "Hybrid   (hole-filled + smoothed)")

    diag = float(np.linalg.norm(orig.bounds[1]-orig.bounds[0]))

    print(f"\nComputing metrics ({args.n_samples:,} sample points) ...")

    W = "="*66
    print(f"\n{W}")
    print("  COMPLETE MESH QUALITY REPORT")
    print(f"{W}")

    # ── 1+2. Chamfer + Hausdorff ─────────────────────────────────
    print("\n[ 1 ]  CHAMFER DISTANCE  (surface closeness, lower=better)")
    print("[ 2 ]  HAUSDORFF DISTANCE (worst-case deviation, lower=better)")
    print("       Computing ...", end=" ", flush=True)
    chamfer, hausdorff, pa, pb, da, db = chamfer_hausdorff(orig, hybr, args.n_samples)
    print("done")
    pct_c = chamfer   / diag * 100
    pct_h = hausdorff / diag * 100
    print(f"  Chamfer   : {chamfer:.6f}   ({pct_c:.4f}% of scene)")
    print(f"  Hausdorff : {hausdorff:.6f}   ({pct_h:.4f}% of scene)")
    c_verdict = "VERY CLOSE ✓" if pct_c < 1.0 else "NOTABLE GAP"
    print(f"  Result    : {c_verdict}")

    # ── 3. F-score ────────────────────────────────────────────────
    print("\n[ 3 ]  F-SCORE  (precision/recall balance, higher=better)")
    print("       Standard threshold = 1% of scene diagonal")
    thresh    = diag * 0.01
    prec, rec, fs = fscore(da, db, thresh)
    thresh2   = diag * 0.02
    prec2, rec2, fs2 = fscore(da, db, thresh2)
    print(f"  Threshold 1% ({thresh:.4f}) : P={prec:.3f}  R={rec:.3f}  F={fs:.4f}")
    print(f"  Threshold 2% ({thresh2:.4f}) : P={prec2:.3f}  R={rec2:.3f}  F={fs2:.4f}")
    f_verdict = "GOOD ✓" if fs > 0.8 else ("MODERATE" if fs > 0.5 else "WEAK")
    print(f"  Result      : {f_verdict}  (F-score @ 1% = {fs:.4f})")

    # ── 4. Normal Consistency ─────────────────────────────────────
    print("\n[ 4 ]  NORMAL CONSISTENCY  (surface orientation, higher=better)")
    print("       Computing ...", end=" ", flush=True)
    nc_mean, nc_std = normal_consistency(orig, hybr, min(args.n_samples, 20000))
    print("done")
    print(f"  Mean abs dot product : {nc_mean:.4f}  (1.0=perfect)")
    print(f"  Std dev              : {nc_std:.4f}")
    n_verdict = "EXCELLENT ✓" if nc_mean > 0.95 else ("GOOD ✓" if nc_mean > 0.85 else "WEAK")
    print(f"  Result               : {n_verdict}")

    # ── 5. Depth Error ────────────────────────────────────────────
    print(f"\n[ 5 ]  DEPTH ERROR  (rendered depth MAE, lower=better)")
    print(f"       Rendering {args.depth_views} views at {args.depth_size}px ...", end=" ", flush=True)
    mae, rmse = depth_error(orig, hybr, args.depth_views, args.depth_size)
    print("done")
    pct_d = mae / diag * 100
    print(f"  MAE  : {mae:.6f}   ({pct_d:.4f}% of scene)")
    print(f"  RMSE : {rmse:.6f}")
    d_verdict = "VERY CLOSE ✓" if pct_d < 1.0 else "MODERATE"
    print(f"  Result: {d_verdict}")

    # ── 6. Watertightness ─────────────────────────────────────────
    print("\n[ 6 ]  WATERTIGHTNESS  (holes, lower=better)")
    oh, obe = count_holes(orig)
    hh, hbe = count_holes(hybr)
    print(f"  Original : {oh} holes  |  {obe} boundary edges")
    print(f"  Hybrid   : {hh} holes  |  {hbe} boundary edges")
    w_delta  = oh - hh
    w_verdict= f"IMPROVED: {w_delta} holes closed ✓" if w_delta>0 else ("SAME" if w_delta==0 else "WORSE")
    print(f"  Result   : {w_verdict}")

    # ── 7. Smoothness ─────────────────────────────────────────────
    print("\n[ 7 ]  SURFACE SMOOTHNESS  (dihedral angle, lower=better)")
    om, os_ = smoothness(orig)
    hm, hs_ = smoothness(hybr)
    print(f"  Original : mean={om:.2f}°  std={os_:.2f}°")
    print(f"  Hybrid   : mean={hm:.2f}°  std={hs_:.2f}°")
    delta    = om - hm
    s_verdict= f"IMPROVED by {delta:.2f}° ✓" if delta>0.5 else ("SAME" if abs(delta)<0.5 else f"ROUGHER by {-delta:.2f}°")
    print(f"  Result   : {s_verdict}")

    # ── 8. Face Quality ───────────────────────────────────────────
    print("\n[ 8 ]  FACE QUALITY  (aspect ratio, lower=better)")
    omn,omed,odeg = face_quality(orig)
    hmn,hmed,hdeg = face_quality(hybr)
    print(f"  Original : mean={omn:.3f}  median={omed:.3f}  degenerate={odeg}")
    print(f"  Hybrid   : mean={hmn:.3f}  median={hmed:.3f}  degenerate={hdeg}")
    q_verdict= "IMPROVED ✓" if hmn<omn-0.05 else ("SAME" if abs(hmn-omn)<0.1 else "SLIGHTLY WORSE")
    print(f"  Result   : {q_verdict}")

    # ── 9. Components ─────────────────────────────────────────────
    print("\n[ 9 ]  MESH INTEGRITY  (components, lower=better)")
    oc = component_count(orig)
    hc = component_count(hybr)
    print(f"  Original : {oc:,} components")
    print(f"  Hybrid   : {hc:,} components")
    c_verdict2= f"IMPROVED: {oc-hc:,} fewer ✓" if hc<oc else ("SAME ✓" if hc==oc else "MORE FRAGMENTS")
    print(f"  Result   : {c_verdict2}")

    # ── SUMMARY ───────────────────────────────────────────────────
    print(f"\n{W}")
    print("  SUMMARY TABLE")
    print(f"{W}")
    print(f"  {'Metric':<28} {'Original':>12} {'Hybrid':>12} {'Result'}")
    print(f"  {'-'*62}")
    rows = [
        ("Chamfer distance",      f"{chamfer:.6f}",  "—",             c_verdict),
        ("Hausdorff distance",    f"{hausdorff:.6f}","—",             c_verdict),
        (f"F-score @ 1% thresh",  "—",               f"{fs:.4f}",    f_verdict),
        ("Normal consistency",    "—",               f"{nc_mean:.4f}",n_verdict),
        ("Depth MAE",             "—",               f"{mae:.6f}",   d_verdict),
        ("Holes (boundary edges)",f"{obe}",           f"{hbe}",       w_verdict),
        ("Smoothness (° mean)",   f"{om:.2f}°",      f"{hm:.2f}°",   s_verdict),
        ("Face quality (AR mean)",f"{omn:.3f}",       f"{hmn:.3f}",  q_verdict),
        ("Components",            f"{oc:,}",          f"{hc:,}",     c_verdict2),
    ]
    for name, oval, hval, verdict in rows:
        print(f"  {name:<28} {oval:>12} {hval:>12}   {verdict}")

    # Score
    wins = sum([
        pct_c  < 1.0,
        fs     > 0.5,
        nc_mean> 0.85,
        pct_d  < 1.0,
        hh     <= oh,
        hm     <= om + 0.5,
        hmn    <= omn + 0.1,
        hc     <= oc,
    ])
    print(f"\n  Score   : {wins}/8 metrics equal or better")
    verdict = ("HYBRID IS BETTER ✓" if wins>=6 else
               "HYBRID IS COMPARABLE" if wins>=4 else
               "NEEDS MORE WORK")
    print(f"  Verdict : {verdict}")
    print(W)


if __name__ == "__main__":
    main()