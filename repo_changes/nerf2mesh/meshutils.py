import numpy as np
import pymeshlab as pml
import trimesh


def _quadric_decimate_pymeshlab(verts, faces, target, optimalplacement=True, remesh=False):
    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target), optimalplacement=optimalplacement)

    if remesh:
        ms.apply_coord_taubin_smoothing()
        ms.meshing_isotropic_explicit_remeshing(iterations=3, targetlen=pml.PercentageValue(1))

    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def _cluster_decimate_pymeshlab(verts, faces, threshold_pct):
    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!
    ms.meshing_decimation_clustering(threshold=pml.PercentageValue(threshold_pct))
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def _subsample_faces(verts, faces, target):
    target = max(4, min(int(target), faces.shape[0]))
    if target >= faces.shape[0]:
        return verts, faces

    keep = np.linspace(0, faces.shape[0] - 1, num=target, dtype=np.int64)
    faces = faces[keep]
    unique_verts, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    verts = verts[unique_verts]
    faces = inverse.reshape(-1, 3).astype(np.int32)
    return verts, faces


def keep_largest_component(verts, faces, min_faces=1):
    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    mesh = trimesh.Trimesh(verts, faces, process=False)
    parts = mesh.split(only_watertight=False)
    if not parts:
        return verts, faces

    parts = [part for part in parts if len(part.faces) >= min_faces]
    if not parts:
        return verts, faces

    largest = max(parts, key=lambda part: len(part.faces))
    verts = largest.vertices.astype(np.float32)
    faces = largest.faces.astype(np.int32)

    print(f'[INFO] keep largest component: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')
    return verts, faces

def isotropic_explicit_remeshing(verts, faces):

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!

    # filters
    # ms.apply_coord_taubin_smoothing()
    ms.meshing_isotropic_explicit_remeshing(iterations=3, targetlen=pml.PercentageValue(1))

    # extract mesh
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(f'[INFO] isotropic explicit remesh: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces
    

def decimate_mesh(verts, faces, target, backend='pymeshlab', remesh=False, optimalplacement=True):
    # optimalplacement: default is True, but for flat mesh must turn False to prevent spike artifect.

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    if backend == 'pyfqmr':
        import pyfqmr
        solver = pyfqmr.Simplify()
        solver.setMesh(verts, faces)
        solver.simplify_mesh(target_count=int(target), preserve_border=False, verbose=False)
        verts, faces, normals = solver.getMesh()
    else:

        try:
            # For huge meshes, do a light clustering pass first to avoid
            # pymeshlab quadric decimation exhausting system RAM.
            huge_face_count = 5_000_000
            if faces.shape[0] > huge_face_count:
                pre_target = max(int(target * 8), 2_000_000)
                if faces.shape[0] > pre_target:
                    print(f'[INFO] pre-reducing huge mesh by face subsampling to ~{pre_target} faces')
                    verts, faces = _subsample_faces(verts, faces, pre_target)
                ratio = target / max(faces.shape[0], 1)
                if ratio < 0.01:
                    threshold_pct = 1.0
                elif ratio < 0.03:
                    threshold_pct = 0.5
                elif ratio < 0.1:
                    threshold_pct = 0.25
                else:
                    threshold_pct = 0.1
                print(f'[INFO] pre-decimating huge mesh with clustering threshold={threshold_pct}%')
                verts, faces = _cluster_decimate_pymeshlab(verts, faces, threshold_pct)

            verts, faces = _quadric_decimate_pymeshlab(
                verts,
                faces,
                target,
                optimalplacement=optimalplacement,
                remesh=remesh,
            )
        except Exception as e:
            print(f'[WARN] pymeshlab decimation failed: {e}')
            try:
                print('[WARN] trying pyfqmr decimation fallback')
                import pyfqmr
                solver = pyfqmr.Simplify()
                solver.setMesh(verts, faces)
                solver.simplify_mesh(target_count=int(target), preserve_border=False, verbose=False)
                verts, faces, normals = solver.getMesh()
            except Exception as e2:
                print(f'[WARN] pyfqmr decimation failed: {e2}')
                try:
                    print('[WARN] trying coarse clustering fallback')
                    verts, faces = _cluster_decimate_pymeshlab(verts, faces, 1.0)
                    if faces.shape[0] > target:
                        verts, faces = _subsample_faces(verts, faces, target)
                except Exception as e3:
                    print(f'[WARN] clustering fallback failed: {e3}')
                    print('[WARN] using face subsampling fallback')
                    verts, faces = _subsample_faces(verts, faces, target)

    print(f'[INFO] mesh decimation: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces


def remove_masked_trigs(verts, faces, mask, dilation=5):
    # mask: 0 == keep, 1 == remove

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces, f_scalar_array=mask) # mask as the quality
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!

    # select faces
    ms.compute_selection_by_condition_per_face(condselect='fq == 0') # select kept faces
    # dilate to aviod holes...
    for _ in range(dilation):
        ms.apply_selection_dilatation()
    ms.apply_selection_inverse(invfaces=True) # invert

    # delete faces
    ms.meshing_remove_selected_faces()

    # clean unref verts
    ms.meshing_remove_unreferenced_vertices()

    # extract
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(f'[INFO] mesh mask trigs: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces    


def remove_masked_verts(verts, faces, mask):
    # mask: 0 == keep, 1 == remove

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces, v_scalar_array=mask) # mask as the quality
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!

    # select verts
    ms.compute_selection_by_condition_per_vertex(condselect='q == 1')

    # delete verts and connected faces
    ms.meshing_remove_selected_vertices()

    # extract
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(f'[INFO] mesh mask verts: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces


def remove_selected_verts(verts, faces, query='(x < 1) && (x > -1) && (y < 1) && (y > -1) && (z < 1 ) && (z > -1)'):

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!

    # select verts
    ms.compute_selection_by_condition_per_vertex(condselect=query)

    # delete verts and connected faces
    ms.meshing_remove_selected_vertices()

    # extract
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(f'[INFO] mesh remove verts: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces

def clean_mesh(verts, faces, v_pct=1, min_f=8, min_d=5, repair=True, remesh=True):
    # verts: [N, 3]
    # faces: [N, 3]

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!

    # filters
    ms.meshing_remove_unreferenced_vertices() # verts not refed by any faces

    if v_pct > 0:
        ms.meshing_merge_close_vertices(threshold=pml.PercentageValue(v_pct)) # 1/10000 of bounding box diagonal

    ms.meshing_remove_duplicate_faces() # faces defined by the same verts
    ms.meshing_remove_null_faces() # faces with area == 0

    if min_d > 0:
        ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pml.PercentageValue(min_d))
    
    if min_f > 0:
        ms.meshing_remove_connected_component_by_face_number(mincomponentsize=min_f)

    if repair:
        # ms.meshing_remove_t_vertices(method=0, threshold=40, repeat=True)
        ms.meshing_repair_non_manifold_edges(method=0)
        ms.meshing_repair_non_manifold_vertices(vertdispratio=0)
    
    if remesh:
        # ms.apply_coord_taubin_smoothing()
        ms.meshing_isotropic_explicit_remeshing(iterations=3, targetlen=pml.PercentageValue(1))

    # extract mesh
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(f'[INFO] mesh cleaning: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces


def decimate_and_refine_mesh(verts, faces, mask, decimate_ratio=0.1, refine_size=0.01, refine_remesh_size=0.02):
    # verts: [N, 3]
    # faces: [M, 3]
    # mask: [M], 0 denotes do nothing, 1 denotes decimation, 2 denotes subdivision

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces, f_scalar_array=mask)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh') # will copy!

    # decimate and remesh
    ms.compute_selection_by_condition_per_face(condselect='fq == 1')
    if decimate_ratio > 0:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int((1 - decimate_ratio) * (mask == 1).sum()), selected=True)

    if refine_remesh_size > 0:
        ms.meshing_isotropic_explicit_remeshing(iterations=3, targetlen=pml.PureValue(refine_remesh_size), selectedonly=True)

    # repair
    ms.set_selection_none(allfaces=True)
    ms.meshing_repair_non_manifold_edges(method=0)
    ms.meshing_repair_non_manifold_vertices(vertdispratio=0)
    
    # refine 
    if refine_size > 0:
        ms.compute_selection_by_condition_per_face(condselect='fq == 2')
        ms.meshing_surface_subdivision_midpoint(threshold=pml.PureValue(refine_size), selected=True)

        # ms.meshing_isotropic_explicit_remeshing(iterations=3, targetlen=pml.PureValue(refine_size), selectedonly=True)

    # extract mesh
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(f'[INFO] mesh decimating & subdividing: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}')

    return verts, faces


# in meshutils.py
def select_bad_and_flat_faces_by_normal(verts, faces, usear=False, aratio=0.02, nfratio_bad=120, nfratio_flat=5):
    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh')

    ms.compute_selection_bad_faces(usear=usear, aratio=aratio, usenf=True, nfratio=nfratio_bad)
    m = ms.current_mesh()
    bad_faces_mask = m.face_selection_array()
    # print('bad_faces_mask cnt: ', sum(bad_faces_mask * 1.0))
    ms.set_selection_none(allfaces=True)

    ms.compute_selection_bad_faces(usear=usear, aratio=aratio, usenf=True, nfratio=nfratio_flat)
    m = ms.current_mesh()
    flat_faces_mask = m.face_selection_array() == False  # reverse
    # print('flat_faces_mask cnt: ', sum(flat_faces_mask * 1.0))
    ms.set_selection_none(allfaces=True)

    return bad_faces_mask, flat_faces_mask
