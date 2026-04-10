"""
hybrid_v2.py — Fast Hybrid Mesh (no pymeshfix)
===============================================
Pure numpy/scipy — fast, Ctrl+C works, no hanging.
Total runtime: under 2 minutes.

Steps:
  1. Load mesh
  2. Find real holes (boundary edge loops)
  3. Fill holes with fan triangulation
  4. Fast Laplacian smoothing (scipy sparse matrix)
  5. Save

Usage:
    python D:/Projects/hybrid_v2.py --mesh D:/Projects/nerf2mesh/output/chair_stage0/mesh_stage0/mesh_0.ply --output D:/Projects/hybrid_output/hybrid_v2.ply
"""

import os, argparse, time
import numpy as np
import trimesh
from collections import defaultdict
from scipy import sparse


def get_args():
    p = argparse.ArgumentParser("Hybrid v2 Fast")
    p.add_argument("--mesh",          required=True)
    p.add_argument("--output",        default="D:/Projects/hybrid_output/hybrid_v2.ply")
    p.add_argument("--smooth_iters",  type=int,   default=3)
    p.add_argument("--smooth_lambda", type=float, default=0.3)
    return p.parse_args()


# ── helpers ──────────────────────────────────────────────────────────────────

def count_boundary_edges(faces):
    ec = defaultdict(int)
    for f in faces:
        for a,b in [(f[0],f[1]),(f[1],f[2]),(f[2],f[0])]:
            ec[(min(a,b),max(a,b))] += 1
    return [k for k,v in ec.items() if v==1]


def find_loops(boundary_edges):
    adj = defaultdict(set)
    for a,b in boundary_edges:
        adj[a].add(b); adj[b].add(a)
    visited=set(); loops=[]
    for start in list(adj.keys()):
        if start in visited: continue
        loop=[]; cur=start
        while cur not in visited:
            visited.add(cur); loop.append(cur)
            nb=[n for n in adj[cur] if n not in visited]
            if not nb: break
            cur=nb[0]
        if len(loop)>=3: loops.append(loop)
    return sorted(loops, key=len, reverse=True)


def build_laplacian(faces, n_verts):
    rows,cols=[],[]
    for f in faces:
        for a,b in [(int(f[0]),int(f[1])),(int(f[1]),int(f[2])),(int(f[2]),int(f[0]))]:
            rows+=[a,b]; cols+=[b,a]
    rows=np.array(rows,dtype=np.int32)
    cols=np.array(cols,dtype=np.int32)
    A   = sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n_verts,n_verts))
    deg = np.array(A.sum(axis=1)).ravel()
    deg[deg==0]=1
    return sparse.diags(1.0/deg) @ A


# ── main steps ───────────────────────────────────────────────────────────────

def main():
    args = get_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    t_total = time.time()

    # 1. Load
    print("\n[1/5] Loading mesh ...", flush=True)
    mesh = trimesh.load(args.mesh, force="mesh")
    print(f"      {len(mesh.vertices):,} verts  {len(mesh.faces):,} faces")

    # 2. Find holes
    print("\n[2/5] Finding boundary holes ...", flush=True)
    t0 = time.time()
    bed = count_boundary_edges(mesh.faces)
    loops = find_loops(bed)
    print(f"      Boundary edges : {len(bed):,}")
    print(f"      Holes found    : {len(loops)}")
    for i,l in enumerate(loops[:8]):
        print(f"        Hole {i+1}: {len(l)} boundary verts")
    print(f"      Done in {time.time()-t0:.1f}s", flush=True)

    # 3. Fill holes — fan triangulation (fast, no external lib)
    print("\n[3/5] Filling holes ...", flush=True)
    t0 = time.time()
    verts = mesh.vertices.copy()
    faces = mesh.faces.copy()
    n_filled = 0

    for loop in loops:
        if len(loop) < 3: continue
        centroid = verts[loop].mean(axis=0)
        ci = len(verts)
        verts = np.vstack([verts, centroid[None]])
        n = len(loop)
        new_faces = np.array([[ci, loop[j], loop[(j+1)%n]] for j in range(n)])
        faces = np.vstack([faces, new_faces])
        n_filled += 1

    print(f"      Holes filled : {n_filled}")
    print(f"      Verts now    : {len(verts):,}  Faces : {len(faces):,}")
    print(f"      Done in {time.time()-t0:.1f}s", flush=True)

    # Fix normals
    filled = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    filled = filled.process(validate=True)
    trimesh.repair.fix_normals(filled)

    # Check holes remaining
    bed2  = count_boundary_edges(filled.faces)
    loops2 = find_loops(bed2)
    print(f"      Holes remaining after fill : {len(loops2)}")

    # 4. Fast Laplacian smoothing
    print(f"\n[4/5] Fast Laplacian smoothing ({args.smooth_iters} iters) ...", flush=True)
    t0 = time.time()

    sv = filled.vertices.astype(np.float64)
    sf = filled.faces

    print(f"      Building sparse matrix ...", flush=True)
    L = build_laplacian(sf, len(sv))
    print(f"      Matrix built in {time.time()-t0:.1f}s", flush=True)

    for i in range(args.smooth_iters):
        ti = time.time()
        sv = (1 - args.smooth_lambda) * sv + args.smooth_lambda * (L @ sv)
        print(f"      Iter {i+1}/{args.smooth_iters}  ({time.time()-ti:.2f}s)", flush=True)

    smoothed = trimesh.Trimesh(vertices=sv, faces=sf, process=False)
    smoothed = smoothed.process(validate=True)
    trimesh.repair.fix_normals(smoothed)
    print(f"      Total smooth time: {time.time()-t0:.1f}s", flush=True)

    # 5. Save
    print("\n[5/5] Saving ...", flush=True)
    smoothed.export(args.output)
    print(f"      Hybrid   -> {args.output}")
    mesh.export(args.output.replace(".ply","_original.ply"))
    print(f"      Original -> {args.output.replace('.ply','_original.ply')}")

    print(f"\n  Original : {len(mesh.vertices):,} verts | {len(mesh.faces):,} faces | {len(loops)} holes")
    print(f"  Hybrid   : {len(smoothed.vertices):,} verts | {len(smoothed.faces):,} faces | {len(loops2)} holes remaining")
    print(f"  Holes closed : {len(loops)-len(loops2)}")
    print(f"  Total time   : {time.time()-t_total:.1f}s")
    print("\nDone!")


if __name__ == "__main__":
    main()