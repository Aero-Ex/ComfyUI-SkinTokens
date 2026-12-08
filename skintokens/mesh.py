import json
import os
import re
import struct
from collections import defaultdict

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree

from comfy_api.latest import Types
from comfy_extras.mesh3d.fileio import gltf_read, mesh_file_read
from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes

# glTF is Y-up; the model was trained on Blender's Z-up import of the same assets: b = G @ g
GLTF_TO_BLENDER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _ignore(key, message):
    # core's merged-geometry warnings (skins, morphs, materials) do not apply: the scene is re-read below
    pass


def read_model(model_3d):
    """glTF document, its buffers and the folder external files resolve against, from a MESH or a File3D."""
    if isinstance(model_3d, Types.File3D):
        data = model_3d.get_bytes()
        fmt = model_3d.format or ("glb" if data[:4] == b"glTF" else "")
        if fmt in ("glb", "gltf"):
            base_dir = os.path.dirname(model_3d.get_source()) if model_3d.is_disk_backed else None
            gltf, buffers, _ = gltf_read.load_gltf(data, base_dir, _ignore)
            return gltf, buffers, base_dir
        if fmt == "obj":
            prim = mesh_file_read.load_obj(data)
        elif fmt == "stl":
            prim = mesh_file_read.load_stl(data)
        else:
            raise ValueError(f"SkinTokens: unsupported 3D format {fmt!r} (supported: glb, gltf, obj, stl)")
        batch = lambda a: torch.from_numpy(a)[None] if a is not None else None
        model_3d = Types.MESH(vertices=batch(prim["positions"]), faces=batch(prim["faces"]), uvs=batch(prim["uvs"]),
                              vertex_colors=batch(prim["colors"]), normals=batch(prim["normals"]))
    glb = mesh_item_to_glb_bytes(model_3d, 0)
    if glb is None:
        raise ValueError("SkinTokens: the mesh is empty.")
    gltf, buffers, _ = gltf_read.load_gltf(glb, None, _ignore)
    return gltf, buffers, None


def _local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    m = np.eye(4)
    m[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]) * np.array(node.get("scale", (1.0, 1.0, 1.0)))
    m[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return m


def _triangles(indices, mode):
    if mode == 4:
        return indices.reshape(-1, 3)
    if len(indices) < 3:
        return np.zeros((0, 3), np.int64)
    if mode == 6:
        return np.stack([np.full(len(indices) - 2, indices[0]), indices[1:-1], indices[2:]], axis=1)
    tris = np.stack([indices[:-2], indices[1:-1], indices[2:]], axis=1)
    tris[1::2] = tris[1::2, ::-1]
    return tris


class Scene:
    """World-space geometry of every mesh node of a glTF scene, keeping track of which node/primitive each vertex came from."""

    def __init__(self, gltf, buffers):
        self.gltf = gltf
        self.buffers = buffers
        nodes = gltf.get("nodes", [])
        scenes = gltf.get("scenes")
        if scenes:
            roots = list(scenes[gltf.get("scene", 0)].get("nodes", []))
        else:
            children = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in children]
        self.roots = roots
        self.world = {}
        self.parent = {}
        order = []
        stack = [(i, np.eye(4), None) for i in reversed(roots)]
        while stack:
            index, parent, parent_index = stack.pop()
            if index in self.world:
                continue
            self.world[index] = parent @ _local_matrix(nodes[index])
            self.parent[index] = parent_index
            order.append(index)
            for child in reversed(nodes[index].get("children", [])):
                stack.append((child, self.world[index], index))

        # Skinned meshes ignore their node transform and are placed by joint world @ inverse bind matrix. When the file is stored at
        # its bind pose every joint gives the same matrix; otherwise the mesh is read posed through linear blend skinning.
        self.prims = []
        self.mesh_world = {}
        self.posed = set()
        vertices, faces = [], []
        offset = 0
        for index in order:
            node = nodes[index]
            if "mesh" not in node:
                continue
            prims = []
            for p, prim in enumerate(gltf["meshes"][node["mesh"]].get("primitives", [])):
                attrs = prim.get("attributes", {})
                if "POSITION" in attrs:
                    pos = gltf_read.to_float(*gltf_read.read_accessor(gltf, buffers, attrs["POSITION"]))[:, :3].astype(np.float64)
                    prims.append((p, prim, pos, self._skin_weights(attrs) if "skin" in node else None))
            if not prims:
                continue
            world = self.world[index]
            bind = None
            if "skin" in node:
                skin = gltf["skins"][node["skin"]]
                bind = np.stack([self.world[j] for j in skin["joints"]])
                if "inverseBindMatrices" in skin:
                    bind = bind @ gltf_read.read_accessor(gltf, buffers, skin["inverseBindMatrices"])[0].reshape(-1, 4, 4).transpose(0, 2, 1)
                used = np.unique(np.concatenate([j[w > 0] for _, _, _, (j, w) in prims]))
                used = used if len(used) else np.zeros(1, np.int64)
                world = bind[used[0]]
                if np.abs(bind[used] - world).max() > 1e-4 * max(1.0, np.abs(world).max()):
                    self.posed.add(index)
                    world = np.eye(4)
            self.mesh_world[index] = world
            flip = np.linalg.det(world[:3, :3]) < 0
            for p, prim, pos, weights in prims:
                count = pos.shape[0]
                baked = None
                if index in self.posed:
                    j, w = weights
                    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
                    m = np.einsum("nk,nkab->nab", w, bind[j])
                    vertices.append(np.einsum("nab,nb->na", m[:, :3, :3], pos) + m[:, :3, 3])
                    baked = {}
                    for name in ("NORMAL", "TANGENT"):
                        if name in prim["attributes"]:
                            vec = gltf_read.to_float(*gltf_read.read_accessor(gltf, buffers, prim["attributes"][name]))
                            xyz = np.einsum("nab,nb->na", m[:, :3, :3], vec[:, :3])
                            xyz /= np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)
                            baked[name] = np.concatenate([xyz, vec[:, 3:]], axis=1).astype(np.float32)
                else:
                    vertices.append(pos @ world[:3, :3].T + world[:3, 3])
                mode = prim.get("mode", 4)
                if mode in (4, 5, 6):
                    if "indices" in prim:
                        idx = gltf_read.read_accessor(gltf, buffers, prim["indices"])[0].reshape(-1).astype(np.int64)
                    else:
                        idx = np.arange(count, dtype=np.int64)
                    tris = _triangles(idx, mode)
                    if flip:
                        tris = tris[:, ::-1]
                    faces.append(tris + offset)
                self.prims.append({"node": index, "prim": p, "offset": offset, "count": count, "skin": weights, "baked": baked})
                offset += count
        if not faces:
            raise ValueError("SkinTokens: no triangle geometry found in the model.")
        self.vertices = np.concatenate(vertices)
        self.faces = np.ascontiguousarray(np.concatenate(faces))

    def _skin_weights(self, attrs):
        joints, weights = [], []
        for k in range(4):
            if f"JOINTS_{k}" not in attrs:
                break
            joints.append(gltf_read.read_accessor(self.gltf, self.buffers, attrs[f"JOINTS_{k}"])[0].astype(np.int64))
            weights.append(gltf_read.to_float(*gltf_read.read_accessor(self.gltf, self.buffers, attrs[f"WEIGHTS_{k}"])))
        return np.concatenate(joints, axis=1), np.concatenate(weights, axis=1)

    def skeleton(self):
        """Joint nodes of the existing skins, their parents, world positions and per-vertex weights [N, J], or None."""
        gltf = self.gltf
        skins = gltf.get("skins", [])
        if not skins:
            return None
        joints = list(dict.fromkeys(j for s in skins for j in s["joints"]))
        column = {n: i for i, n in enumerate(joints)}
        parents = []
        for n in joints:
            p = self.parent.get(n)
            while p is not None and p not in column:
                p = self.parent.get(p)
            parents.append(-1 if p is None else column[p])
        weights = np.zeros((self.vertices.shape[0], len(joints)))
        for rec in self.prims:
            node = gltf["nodes"][rec["node"]]
            if "skin" not in node:
                continue
            skin_joints = np.array([column[j] for j in skins[node["skin"]]["joints"]])
            j, w = rec["skin"]
            rows = np.arange(rec["offset"], rec["offset"] + rec["count"])
            for c in range(j.shape[1]):
                np.add.at(weights, (rows, skin_joints[j[:, c]]), w[:, c])
        positions = np.stack([self.world[n][:3, 3] for n in joints])
        return joints, parents, positions, weights


def dfs_order(parents):
    sons = defaultdict(list)
    stack = []
    for i, p in enumerate(parents):
        if p == -1:
            stack.append(i)
        else:
            sons[p].append(i)
    order = []
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(reversed(sons[u]))
    return order


def trim_skeleton(parents, has_skin):
    """Upstream trim: drop joints without skin unless they carry a branch. Returns kept joint indices in DFS order and their parents."""
    n = len(parents)
    order = dfs_order(parents)
    if has_skin.any():
        sons = defaultdict(list)
        for u in order:
            if parents[u] != -1:
                sons[parents[u]].append(u)
        sub = [False] * n
        for u in reversed(order):
            sub[u] = bool(has_skin[u]) or any(sub[v] for v in sons[u])
        good = {u: [v for v in sons[u] if sub[v]] for u in range(n)}
        keep = [False] * n
        for u in order:
            p = parents[u]
            if has_skin[u] or len(good[u]) >= 2:
                keep[u] = True
            elif len(good[u]) == 1 and p != -1:
                keep[u] = len(good[p]) >= 2 or (len(good[p]) == 1 and good[p][0] != u)
    else:
        keep = [True] * n
    kept = [u for u in order if keep[u]]
    position = {u: i for i, u in enumerate(kept)}
    new_parents = []
    for u in kept:
        p = parents[u]
        while p != -1 and p not in position:
            p = parents[p]
        new_parents.append(-1 if p == -1 else position[p])
    if new_parents.count(-1) > 1:
        raise ValueError("SkinTokens: the existing skeleton has several root bones; use_skeleton needs a single hierarchy.")
    return kept, new_parents


def face_normals(vertices, faces):
    """Unit face normals, zero for degenerate faces (trimesh with process=False)."""
    cross = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    norm = np.sqrt((cross * cross).sum(axis=1))
    valid = norm > 1e-13
    out = np.zeros_like(cross)
    out[valid] = cross[valid] / norm[valid, None]
    return out


def sample_points(vertices, faces, face_normals, rng, count=54000):
    """Upstream predict sampler: area-weighted surface samples with their face normals."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    weight_cum = np.cumsum(np.sqrt((np.cross(b - a, c - a) ** 2).sum(axis=1)))
    face_index = np.searchsorted(weight_cum, rng.random(count) * weight_cum[-1])
    lengths = rng.random((count, 2, 1))
    lengths[lengths.sum(axis=1).reshape(-1) > 1.0] -= 1.0
    lengths = np.abs(lengths)
    vectors = np.stack([b - a, c - a], axis=1)[face_index]
    return (vectors * lengths).sum(axis=1) + a[face_index], face_normals[face_index]


def farthest_points(points, count):
    """Farthest point sampling starting from the first point, [n, 3] -> indices [count]."""
    selected = torch.empty(count, dtype=torch.long, device=points.device)
    distance = torch.full((points.shape[0],), float("inf"), device=points.device)
    farthest = torch.zeros((), dtype=torch.long, device=points.device)
    for i in range(count):
        selected[i] = farthest
        distance = torch.minimum(distance, ((points - points[farthest]) ** 2).sum(dim=-1))
        farthest = torch.argmax(distance)
    return selected


def vertex_normals(vertices, faces, face_normals):
    """Angle-weighted vertex normals (trimesh's), zero for vertices without faces."""
    tri = vertices[faces]

    def unit(a):
        n = np.sqrt((a * a).sum(axis=1))
        return a / np.where(n > 1e-13, n, 1.0)[:, None]

    u, v, w = unit(tri[:, 1] - tri[:, 0]), unit(tri[:, 2] - tri[:, 0]), unit(tri[:, 2] - tri[:, 1])
    angles = np.zeros((len(faces), 3))
    angles[:, 0] = np.arccos(np.clip((u * v).sum(axis=1), -1, 1))
    angles[:, 1] = np.arccos(np.clip((-u * w).sum(axis=1), -1, 1))
    angles[:, 2] = np.pi - angles[:, 0] - angles[:, 1]
    angles[(angles < 1e-8).any(axis=1)] = 0.0
    ok = (face_normals * face_normals).sum(axis=1) > 0.5
    f, fn, fa = faces[ok], face_normals[ok], angles[ok]
    if not fa.all():
        weight = np.bincount(f.ravel(), weights=fa.ravel(), minlength=len(vertices))
        fa = np.where(weight[f] > 0.0, fa, 1.0)
    contrib = (fa[:, :, None] * fn[:, None, :]).reshape(-1, 3)
    return unit(np.stack([np.bincount(f.ravel(), weights=contrib[:, c], minlength=len(vertices)) for c in range(3)], axis=1))


def bone_distances(points, joints, parents):
    """Distance [N, J] from points to each bone: head to each child head, leaves extruded away from their parent by half the mean bone length."""
    children = defaultdict(list)
    for i, p in enumerate(parents):
        if p != -1:
            children[p].append(i)
    lengths = [np.linalg.norm(joints[i] - joints[p]) for i, p in enumerate(parents) if p != -1]
    extrude = 0.5 * np.mean(lengths) if lengths else 0.05
    out = np.full((len(points), len(joints)), np.inf)
    for i, d in enumerate(bone_directions(joints, parents)):
        for tail in [joints[c] for c in children[i]] or [joints[i] + d * extrude]:
            ab = tail - joints[i]
            t = np.clip(((points - joints[i]) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
            out[:, i] = np.minimum(out[:, i], np.linalg.norm(points - joints[i] - t[:, None] * ab, axis=1))
    return out


def clean_weights(vertices, faces, weights, distance, threshold=0.01):
    """Drop a bone's weight on surface patches that do not connect back to that bone's territory (vertices within 1.5x the
    distance of their nearest bone, distance from bone_distances), e.g. thigh weight on a hand resting on the thigh.
    Patches are found on the mesh welded at seams."""
    extent = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    _, weld = np.unique(np.round(vertices / (extent * 1e-6)).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    count = weld.max() + 1
    edges = weld[np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])]
    territory = distance <= 1.5 * distance.min(axis=1, keepdims=True) + 0.01 * extent
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    out = weights.copy()
    for j in range(weights.shape[1]):
        region = np.zeros(count, bool)
        region[weld[w[:, j] > threshold]] = True
        seed = np.zeros(count, bool)
        seed[weld[territory[:, j]]] = True
        e = edges[region[edges[:, 0]] & region[edges[:, 1]]]
        _, label = connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(count, count)), directed=False)
        keep = np.isin(label, np.unique(label[region & seed]))
        out[~keep[weld], j] = 0.0
    lost = out.sum(axis=1) <= 0
    out[lost] = weights[lost]
    return out


def refine_finger_joints(vertices, weights, joints, parents, step):
    """Move finger joints (below the first joint of each chain under a joint with 4+ children) to the centre of the band
    where their weight meets their parent's, at most `step` away. Joint tokens sit on a grid of that step, about a finger
    segment wide; the decoded weights mark the knuckles at full resolution."""
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    top2 = np.sort(np.argsort(-w, axis=1)[:, :2], axis=1)
    children = defaultdict(list)
    for i, p in enumerate(parents):
        if p != -1:
            children[p].append(i)
    fingers, stack = [], [c for h in children if len(children[h]) >= 4 for c in children[h]]
    while stack:
        for c in children[stack.pop()]:
            fingers.append(c)
            stack.append(c)
    out = joints.copy()
    for j in fingers:
        p = parents[j]
        low = np.minimum(w[:, j], w[:, p])
        band = (top2[:, 0] == min(j, p)) & (top2[:, 1] == max(j, p)) & (low > 0.25)
        if band.sum() < 3:
            continue
        shift = (vertices[band] * low[band, None]).sum(axis=0) / low[band].sum() - joints[j]
        out[j] = joints[j] + shift * min(1.0, step / max(np.linalg.norm(shift), 1e-12))
    return out


def geodesic_skin(vertices, faces, joints, alpha=0.5, link_dis=1e-5):
    """Upstream voxel_skin postprocess: inverse geodesic distance from each joint over the mesh edge graph, [N, J]."""
    n = len(vertices)
    dist, idx = cKDTree(vertices).query(vertices, 4)
    mask = (dist[:, 1:] > 0) & (dist[:, 1:] < link_dis)
    src_close = np.repeat(np.arange(n), 3)[mask.ravel()]
    dst_close = idx[:, 1:][mask]
    w_close = dist[:, 1:][mask]
    src = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    dst = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    w = np.sqrt(((vertices[src] - vertices[dst]) ** 2).sum(axis=-1))
    graph = csr_matrix((np.concatenate([w_close, w]), (np.concatenate([src_close, src]), np.concatenate([dst_close, dst]))), shape=(n, n))
    _, joint_vertex = cKDTree(vertices).query(joints)
    d = shortest_path(graph, method="D", directed=False, indices=joint_vertex)
    unreachable = np.isinf(d).all(axis=0)
    if unreachable.any():
        k = min(len(joints), 3)
        jd, ji = cKDTree(joints).query(vertices[unreachable], k)
        d[ji.reshape(-1, k), np.repeat(np.where(unreachable)[0], k).reshape(-1, k)] = jd.reshape(-1, k)
    finite = d[np.isfinite(d)]
    max_dis = finite.max()
    d = np.maximum(np.nan_to_num(d, nan=max_dis, posinf=max_dis, neginf=max_dis), 1e-6)
    skin = (1.0 / ((1 - alpha) * d + alpha * d ** 2)) ** 2
    return (skin / skin.sum(axis=0)).T


def bone_rotation(direction):
    """Blender's vec_roll_to_mat3 with roll 0: rest rotation of a bone pointing along direction (unit, Blender space)."""
    x, y, z = direction
    theta = 1.0 + y
    theta_alt = x * x + z * z
    if theta > 6.1e-3 or theta_alt > 2.5e-4 ** 2:
        if theta <= 6.1e-3:
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125
        return np.array([[1 - x * x / theta, x, -x * z / theta],
                         [-x, y, -z],
                         [-x * z / theta, z, 1 - z * z / theta]])
    return np.diag([-1.0, -1.0, 1.0])


def bone_directions(joints, parents):
    """Bone tail directions: towards the child that continues the chain (the one most in line with the parent-to-head
    direction, +Z for the root). Leaves continue their parent's direction."""
    out = np.zeros_like(joints)
    children = defaultdict(list)
    for i, p in enumerate(parents):
        d = joints[i] - joints[p] if p != -1 else np.zeros(3)
        n = np.linalg.norm(d)
        out[i] = d / n if p != -1 and n >= 1e-6 else (0.0, 0.0, 1.0)
        if p != -1:
            children[p].append(i)
    incoming = out.copy()
    for i, kids in children.items():
        offsets = joints[kids] - joints[i]
        lengths = np.linalg.norm(offsets, axis=1)
        if lengths.max() >= 1e-6:
            d = offsets[lengths >= 1e-6] / lengths[lengths >= 1e-6, None]
            out[i] = d[np.argmax(d @ incoming[i])]
    return out


def _quaternion(m):
    """Rotation matrix -> glTF quaternion [x, y, z, w] (Shepperd's method, stable near 180 degrees)."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        r = np.sqrt(1.0 + t) * 2
        q = [(m[2, 1] - m[1, 2]) / r, (m[0, 2] - m[2, 0]) / r, (m[1, 0] - m[0, 1]) / r, r / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        r = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [r / 4, (m[0, 1] + m[1, 0]) / r, (m[0, 2] + m[2, 0]) / r, (m[2, 1] - m[1, 2]) / r]
    elif m[1, 1] > m[2, 2]:
        r = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / r, r / 4, (m[1, 2] + m[2, 1]) / r, (m[0, 2] - m[2, 0]) / r]
    else:
        r = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / r, (m[1, 2] + m[2, 1]) / r, r / 4, (m[1, 0] - m[0, 1]) / r]
    q = np.array(q)
    return (q / np.linalg.norm(q)).tolist()


def joint_world_matrices(joints_b, parents):
    """glTF world rest matrices of the bones: Blender bone frames (roll 0) expressed in glTF world space, bone along local +Y."""
    directions = bone_directions(joints_b, parents)
    out = []
    for head, d in zip(joints_b, directions):
        m = np.eye(4)
        m[:3, :3] = GLTF_TO_BLENDER.T @ bone_rotation(d)
        m[:3, 3] = GLTF_TO_BLENDER.T @ head
        out.append(m)
    return np.stack(out)


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
# per convention: pelvis, spine(k), neck(k), head, arm chain, finger(side, name, j), leg chain; {S} side letter, {Side} side word
CONVENTIONS = {
    "mixamo": ("Hips", lambda k: "Spine" if k == 1 else f"Spine{k - 1}", lambda k: "Neck" if k == 1 else f"Neck{k - 1}", "Head",
               ("{Side}Shoulder", "{Side}Arm", "{Side}ForeArm", "{Side}Hand"), "{Side}Hand{Finger}{j}",
               ("{Side}UpLeg", "{Side}Leg", "{Side}Foot", "{Side}ToeBase")),
    "ue5": ("pelvis", lambda k: f"spine_{k:02d}", lambda k: f"neck_{k:02d}", "head",
            ("clavicle_{s}", "upperarm_{s}", "lowerarm_{s}", "hand_{s}"), "{finger}_{j:02d}_{s}",
            ("thigh_{s}", "calf_{s}", "foot_{s}", "ball_{s}")),
    "vroid": ("J_Bip_C_Hips", lambda k: ("J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest")[k - 1] if k <= 3 else f"J_Bip_C_UpperChest{k - 2}",
              lambda k: "J_Bip_C_Neck" if k == 1 else f"J_Bip_C_Neck{k}", "J_Bip_C_Head",
              ("J_Bip_{S}_Shoulder", "J_Bip_{S}_UpperArm", "J_Bip_{S}_LowerArm", "J_Bip_{S}_Hand"), "J_Bip_{S}_{Finger}{j}",
              ("J_Bip_{S}_UpperLeg", "J_Bip_{S}_LowerLeg", "J_Bip_{S}_Foot", "J_Bip_{S}_ToeBase")),
}


def convention_names(names, joints_b, parents, convention):
    """Humanoid bone names (CONVENTIONS) for Blender-space joints. Returns names and parents; for UE5 a root bone at the
    origin is appended as the new parent of the pelvis. Unrecognised bones keep their names, except for VRoid where they
    become J_Sec_ chains (hair under the head, skirt under the hips)."""
    names, parents = list(names), list(parents)
    children = defaultdict(list)
    roots = []
    for i, p in enumerate(parents):
        (roots if p == -1 else children[p]).append(i)
    order = []
    stack = list(reversed(roots))
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(reversed(children[u]))
    count = {}
    for u in reversed(order):
        count[u] = sum(1 + count[c] for c in children[u])
    pelvis_name, spine_name, neck_name, head_name, arm_names, finger_name, leg_names = CONVENTIONS[convention]
    rename = {}

    def largest(u):
        return max(children[u], key=lambda c: count[c]) if children[u] else None

    def upward(u, c):
        d = joints_b[c] - joints_b[u]
        return d[2] / max(np.linalg.norm(d), 1e-12)

    def chain(start, labels, side):
        """Labels start and its largest-subtree descendants; returns the node given the last label, or None."""
        cur = start
        for label in labels:
            if cur is None:
                return None
            rename[cur] = label.format(S=side[0], s=side[0].lower(), Side=side)
            last = cur
            cur = largest(cur)
        return last

    def two_sides(nodes):
        """The two largest subtrees, left (+X) first."""
        return sorted(sorted(nodes, key=lambda c: count[c], reverse=True)[:2], key=lambda c: joints_b[c][0], reverse=True)

    pelvis = next((u for u in order if len(children[u]) >= 3), order[0])
    rename[pelvis] = pelvis_name
    top, hips = set(), {pelvis}  # neck and head, hips and thighs: where VRoid hangs hair and skirt chains
    torso = largest(pelvis)
    chest, spine, k = None, torso, 1
    while spine is not None:
        rename[spine] = spine_name(k)
        if len(children[spine]) >= 3:
            chest = spine
            break
        spine, k = largest(spine), k + 1

    if chest is not None:
        arms = two_sides(children[chest])
        rest = [c for c in children[chest] if c not in arms]
        neck, k = (max(rest, key=lambda c: upward(chest, c)) if rest else None), 1
        while neck is not None:
            up = max(children[neck], key=lambda c: upward(neck, c)) if children[neck] else None
            top.add(neck)
            if up is None or upward(neck, up) < 0.0:  # hair hangs down from the head
                rename[neck] = head_name
                break
            rename[neck] = neck_name(k)
            neck, k = up, k + 1
        for arm, side in zip(arms, ("Left", "Right")):
            hand = chain(arm, arm_names, side)
            if hand is None or not children[hand]:
                continue
            thumb = min(children[hand], key=lambda f: np.linalg.norm(joints_b[f] - joints_b[hand]))  # the thumb starts nearest the wrist
            # the other fingers in order of distance from the thumb across the palm: index first, pinky last
            along = joints_b[hand] - joints_b[parents[hand]]
            along = along / max(np.linalg.norm(along), 1e-12)
            across = joints_b[thumb] - joints_b[hand]
            across = across - (across @ along) * along
            fingers = [thumb] + sorted([f for f in children[hand] if f != thumb], key=lambda f: -(joints_b[f] - joints_b[hand]) @ across)
            labels = FINGERS if len(fingers) != 3 else ("Thumb", "Index", "Pinky")
            for fi, f in enumerate(fingers):
                finger = labels[fi] if fi < len(labels) else f"Finger{fi}"
                if convention == "vroid" and finger == "Pinky":
                    finger = "Little"
                j = 1
                while f is not None:
                    rename[f] = finger_name.format(S=side[0], s=side[0].lower(), Side=side, Finger=finger, finger=finger.lower(), j=j)
                    f, j = largest(f), j + 1

    lowest = {}
    for u in reversed(order):
        lowest[u] = min([joints_b[u][2]] + [lowest[c] for c in children[u]])
    legs = sorted([c for c in children[pelvis] if c != torso], key=lambda c: lowest[c])[:2]  # legs reach the feet, skirt chains do not
    for leg, side in zip(sorted(legs, key=lambda c: joints_b[c][0], reverse=True), ("Left", "Right")):
        chain(leg, leg_names, side)
        hips.add(leg)

    for i, name in rename.items():
        names[i] = name
    if convention == "vroid":
        chains = defaultdict(int)
        place = {}
        for u in order:
            if u in rename:
                continue
            p = parents[u]
            if p in place and largest(p) == u:  # continues the parent's chain
                group, n, k = place[p][0], place[p][1], place[p][2] + 1
            else:
                anchor = p
                while anchor != -1 and anchor not in rename:
                    anchor = parents[anchor]
                group = "Hair" if anchor in top else "Skirt" if anchor in hips else "Bust" if anchor == chest else ""
                chains[group] += 1
                n, k = chains[group], 1
            place[u] = (group, n, k)
            names[u] = f"J_Sec_{group}{n}_{k:02d}"
    if convention == "ue5":
        names.append("root")
        parents.append(-1)
        parents[pelvis] = len(names) - 1
    return names, parents


def mixamo_end_joints(joints_b, names, parents):
    """Append Mixamo's unweighted end joints (HeadTop_End, <side>Toe_End, finger 4) to the matching leaves, one bone length further on."""
    joints_b, names, parents = list(joints_b), list(names), list(parents)
    leaves = set(range(len(names))) - set(parents)
    for i in sorted(leaves):
        finger = re.fullmatch(r"(.+Hand(?:Thumb|Index|Middle|Ring|Pinky))(\d)", names[i])
        if names[i] == "Head":
            end = "HeadTop_End"
        elif names[i].endswith("ToeBase"):
            end = names[i][:-len("ToeBase")] + "Toe_End"
        elif finger:
            end = finger.group(1) + str(int(finger.group(2)) + 1)
        else:
            continue
        p = parents[i]
        joints_b.append(2 * joints_b[i] - joints_b[p] if p != -1 else joints_b[i])
        names.append(end)
        parents.append(i)
    return np.stack(joints_b), names, parents


def _mime(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


class GlbWriter:
    """Rewrites a parsed glTF into one GLB with a single binary buffer, so new accessors can be appended."""

    def __init__(self, gltf, buffers, base_dir):
        self.gltf = gltf
        self.bin = bytearray()
        offsets = []
        for buf in buffers:
            offsets.append(len(self.bin))
            self.bin += buf
            self._pad()
        for view in gltf.get("bufferViews", []):
            view["byteOffset"] = offsets[view.get("buffer", 0)] + view.get("byteOffset", 0)
            view["buffer"] = 0
        for image in gltf.get("images", []):
            if "uri" in image:
                data = gltf_read.load_buffers({"buffers": [{"uri": image.pop("uri")}]}, None, base_dir)[0]
                image["bufferView"] = self.view(data)
                image.setdefault("mimeType", _mime(data))

    def _pad(self):
        self.bin += b"\x00" * (-len(self.bin) % 8)

    def view(self, data, target=None, stride=None):
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        if stride is not None:
            view["byteStride"] = stride
        self.bin += data
        self._pad()
        self.gltf.setdefault("bufferViews", []).append(view)
        return len(self.gltf["bufferViews"]) - 1

    def accessor(self, array, kind, component, target=None):
        array = np.ascontiguousarray(array)
        stride = array.itemsize * array.shape[1] if target == 34962 else None
        acc = {"bufferView": self.view(array.tobytes(), target, stride), "componentType": component, "count": int(array.shape[0]), "type": kind}
        self.gltf.setdefault("accessors", []).append(acc)
        return len(self.gltf["accessors"]) - 1

    def glb(self):
        self.gltf["buffers"] = [{"byteLength": len(self.bin)}]
        data = json.dumps(self.gltf, separators=(",", ":")).encode("utf-8")
        data += b" " * (-len(data) % 4)
        total = 12 + 8 + len(data) + 8 + len(self.bin)
        return b"".join([struct.pack("<4sII", b"glTF", 2, total), struct.pack("<II", len(data), 0x4E4F534A), data,
                         struct.pack("<II", len(self.bin), 0x004E4942), bytes(self.bin)])


def write_rig(scene, base_dir, joint_nodes, joint_world, weights, new_names=None, new_parents=None):
    """Skins every mesh node of the scene to the joints and returns GLB bytes.
    New skeleton: joint_nodes is None and nodes are created from new_names/new_parents. Existing skeleton: joint_nodes are its node indices.
    joint_world [J, 4, 4] glTF world rest matrices, weights [N, J] per scene vertex."""
    gltf = scene.gltf
    writer = GlbWriter(gltf, scene.buffers, base_dir)
    nodes = gltf["nodes"]
    if joint_nodes is None:
        old_joints = {j for s in gltf.get("skins", []) for j in s["joints"]}
        animations = []
        for anim in gltf.get("animations", []):
            anim["channels"] = [c for c in anim["channels"] if c["target"].get("node") not in old_joints]
            if anim["channels"]:
                animations.append(anim)
        if animations:
            gltf["animations"] = animations
        else:
            gltf.pop("animations", None)
        base = len(nodes)
        joint_nodes = list(range(base, base + len(new_names)))
        for j, (name, p) in enumerate(zip(new_names, new_parents)):
            local = joint_world[j] if p == -1 else np.linalg.inv(joint_world[p]) @ joint_world[j]
            nodes.append({"name": name, "translation": local[:3, 3].tolist(), "rotation": _quaternion(local[:3, :3])})
        for j, p in enumerate(new_parents):
            if p != -1:
                nodes[base + p].setdefault("children", []).append(base + j)
        nodes.append({"name": "Armature", "children": [base + j for j, p in enumerate(new_parents) if p == -1]})
        if gltf.get("scenes"):
            gltf["scenes"][gltf.get("scene", 0)].setdefault("nodes", []).append(len(nodes) - 1)
        else:
            gltf["scenes"] = [{"nodes": scene.roots + [len(nodes) - 1]}]
            gltf["scene"] = 0
    for node in nodes:
        node.pop("skin", None)

    count = weights.shape[1]
    if count < 4:
        weights = np.pad(weights, ((0, 0), (0, 4 - count)))
    top = np.argsort(-weights, axis=1)[:, :4]
    top_w = np.take_along_axis(weights, top, axis=1)
    top[top >= count] = 0
    top_w = (top_w / np.maximum(top_w.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    joint_type = (np.uint8, 5121) if len(joint_nodes) <= 256 else (np.uint16, 5123)

    skins, skin_of = [], {}
    meshes = gltf["meshes"]
    used_meshes = set()
    for index in dict.fromkeys(rec["node"] for rec in scene.prims):
        node = nodes[index]
        key = scene.mesh_world[index].round(9).tobytes()
        if key not in skin_of:
            ibm = np.linalg.inv(joint_world) @ scene.mesh_world[index]
            skin_of[key] = len(skins)
            skins.append({"joints": joint_nodes, "inverseBindMatrices": writer.accessor(ibm.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), "MAT4", 5126)})
        node["skin"] = skin_of[key]
        if node["mesh"] in used_meshes:  # instanced mesh: each instance carries its own weights
            meshes.append(json.loads(json.dumps(meshes[node["mesh"]])))
            node["mesh"] = len(meshes) - 1
        used_meshes.add(node["mesh"])
    for rec in scene.prims:
        node = nodes[rec["node"]]
        attrs = meshes[node["mesh"]]["primitives"][rec["prim"]]["attributes"]
        for k in range(1, 4):
            attrs.pop(f"JOINTS_{k}", None)
            attrs.pop(f"WEIGHTS_{k}", None)
        rows = slice(rec["offset"], rec["offset"] + rec["count"])
        if rec["baked"] is not None:
            pos = scene.vertices[rows].astype(np.float32)
            attrs["POSITION"] = writer.accessor(pos, "VEC3", 5126, 34962)
            gltf["accessors"][attrs["POSITION"]].update(min=pos.min(axis=0).tolist(), max=pos.max(axis=0).tolist())
            for name, vec in rec["baked"].items():
                attrs[name] = writer.accessor(vec, f"VEC{vec.shape[1]}", 5126, 34962)
        attrs["JOINTS_0"] = writer.accessor(top[rows].astype(joint_type[0]), "VEC4", joint_type[1], 34962)
        attrs["WEIGHTS_0"] = writer.accessor(top_w[rows], "VEC4", 5126, 34962)
    gltf["skins"] = skins
    return writer.glb()
