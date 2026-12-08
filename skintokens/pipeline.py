import numpy as np
import torch
from scipy.spatial import cKDTree

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils

from . import mesh as m
from . import tokenizer as tk
from .model import COND_TOKENS, MESH_TOKENS, TOKENS_PER_SKIN, SkinTokens

PROBE_VERTICES = 32768


def load_skintokens(path):
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    if "vae.fsq_out.weight" not in sd or "llm.model.embed_tokens.weight" not in sd:
        raise RuntimeError("Not a converted SkinTokens checkpoint. Convert the release grpo_1400.ckpt with convert_skintokens.py.")
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    supported = [torch.bfloat16, torch.float32]
    weight_dtype = sd["llm.model.embed_tokens.weight"].dtype
    dtype = comfy.model_management.unet_dtype(load_device, comfy.utils.calculate_parameters(sd), supported, weight_dtype=weight_dtype)
    compute_dtype = comfy.model_management.unet_manual_cast(dtype, load_device, supported) or dtype
    if comfy.utils.detect_layer_quantization(sd, "") is not None:
        operations = comfy.ops.mixed_precision_ops({}, compute_dtype, disabled=comfy.ops.get_disabled_quant_formats(load_device))
    else:
        operations = comfy.ops.pick_operations(dtype, compute_dtype, load_device=load_device)
    model = SkinTokens(dtype, offload_device, operations, compute_dtype)
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device, fast_disk=comfy.storage.state_dict_fast_disk(sd))
    model.load_state_dict(sd, strict=True, assign=patcher.is_dynamic())
    return patcher


def rig(patcher, model_3d, seed=0, num_beams=10, top_k=5, top_p=0.95, temperature=1.0, repetition_penalty=2.0,
        use_skeleton=False, bone_names="articulated", postprocess=False, skeleton_style="articulation"):
    """Rig a mesh or 3D file; returns GLB bytes with the skeleton and skin weights added."""
    gltf, buffers, base_dir = m.read_model(model_3d)
    scene = m.Scene(gltf, buffers)
    vertices = scene.vertices @ m.GLTF_TO_BLENDER.T

    skeleton = scene.skeleton()
    if skeleton is None and use_skeleton:
        raise ValueError("SkinTokens: use_skeleton needs a model that already has a skinned skeleton.")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    if skeleton is not None:
        joint_nodes, parents, positions, weights = skeleton
        kept, kept_parents = m.trim_skeleton(parents, weights.sum(axis=0) > 1e-6)
        kept_b = positions[kept] @ m.GLTF_TO_BLENDER.T
        lo, hi = np.minimum(lo, kept_b.min(axis=0)), np.maximum(hi, kept_b.max(axis=0))
    center = (hi + lo) / 2
    scale = (hi - lo).max() / 2
    v = (vertices - center) / scale

    rng = np.random.default_rng(seed)
    face_normals = m.face_normals(v, scene.faces)
    points, normals = m.sample_points(v, scene.faces, face_normals, rng)
    n = len(points)
    mesh_subset = np.random.default_rng(0).choice(n, MESH_TOKENS * 4, replace=MESH_TOKENS * 4 > n)
    cond_subset = rng.choice(n, COND_TOKENS * 4, replace=COND_TOKENS * 4 > n)

    comfy.model_management.load_models_gpu([patcher])
    model = patcher.model
    device = patcher.load_device
    pts = torch.from_numpy(points).float().to(device)[None]
    nrm = torch.from_numpy(normals).float().to(device)[None]
    mesh_subset = torch.from_numpy(mesh_subset).to(device)
    cond_subset = torch.from_numpy(cond_subset).to(device)
    mesh_query = mesh_subset[m.farthest_points(pts[0, mesh_subset], MESH_TOKENS)]
    cond_query = cond_subset[m.farthest_points(pts[0, cond_subset], COND_TOKENS)]
    prefix, cond = model.encode(pts, nrm, mesh_query, cond_query)

    if use_skeleton:
        start = tk.tokenize((kept_b - center) / scale, kept_parents, skeleton_style)
    else:
        start = [tk.BOS, tk.STYLES[skeleton_style]]
    ids = start + model.generate(prefix, start, num_beams, top_k, top_p, temperature, repetition_penalty, seed)
    eos = ids.index(tk.EOS)
    joints, parents = tk.detokenize(ids[:eos + 1])
    skin_tokens = ids[eos + 1:eos + 1 + len(joints) * TOKENS_PER_SKIN]
    if len(skin_tokens) != len(joints) * TOKENS_PER_SKIN:
        raise RuntimeError("SkinTokens generated fewer skin tokens than bones.")
    skin_ids = torch.tensor(skin_tokens, device=device).reshape(len(joints), TOKENS_PER_SKIN) - tk.VOCAB_SIZE
    # decoded at the mesh vertices themselves; upstream's 8-NN copy from surface samples bleeds between nearby parts
    verts = torch.from_numpy(v).float().to(device)[None]
    vnormals = torch.from_numpy(m.vertex_normals(v, scene.faces, face_normals)).float().to(device)[None]
    distance = m.bone_distances(v, joints, parents)
    every = torch.arange(len(v), device=device)
    rows = [every] * len(joints)
    if len(v) > PROBE_VERTICES:
        # dense meshes: decode every bone on a vertex sample first, then each vertex only for the bones that weigh
        # anything at its nearest sampled vertices (and its nearest bone)
        probe = np.random.default_rng(0).choice(len(v), PROBE_VERTICES, replace=False)
        idx = torch.from_numpy(probe).to(device)
        coarse = model.skin_weights(skin_ids, cond, verts[:, idx], vnormals[:, idx], [every[:PROBE_VERTICES]] * len(joints)).cpu().numpy()
        coarse = coarse > 1e-3 * np.maximum(coarse.sum(axis=1, keepdims=True), 1e-12)
        used = np.zeros(distance.shape, dtype=bool)
        used[np.arange(len(v)), distance.argmin(axis=1)] = True
        for nearest in cKDTree(v[probe]).query(v, k=8)[1].T:
            used |= coarse[nearest]
        rows = [torch.from_numpy(np.flatnonzero(used[:, j])).to(device) for j in range(len(joints))]
    skin = model.skin_weights(skin_ids, cond, verts, vnormals, rows).cpu().numpy().astype(np.float64)
    skin = m.clean_weights(v, scene.faces, skin, distance)
    if not use_skeleton:
        joints = m.refine_finger_joints(v, skin, joints, parents, 2.0 / tk.NUM_DISCRETE)
    if postprocess:
        skin = skin * m.geodesic_skin(v, scene.faces, joints)
        skin = skin / np.maximum(skin.sum(axis=1, keepdims=True), 1e-8)

    if use_skeleton:
        nodes = [joint_nodes[k] for k in kept]
        return m.write_rig(scene, base_dir, nodes, np.stack([scene.world[k] for k in nodes]), skin)

    joints_b = joints * scale + center
    joint_world = m.joint_world_matrices(joints_b, parents)
    names = [f"bone_{i}" for i in range(len(joints))]
    if bone_names != "articulated":
        names, parents = m.convention_names(names, joints_b, parents, bone_names)
        if len(names) > len(joints):
            joint_world = np.concatenate([joint_world, m.joint_world_matrices(np.zeros((1, 3)), [-1])])
    if bone_names in ("mixamo", "vroid"):
        # Mixamo and VRM store the rest pose with no joint rotation and apply animation as local rotations
        if bone_names == "mixamo":
            joints_b, names, parents = m.mixamo_end_joints(joints_b, names, parents)
        joint_world = np.tile(np.eye(4), (len(names), 1, 1))
        joint_world[:, :3, 3] = joints_b @ m.GLTF_TO_BLENDER
    skin = np.concatenate([skin, np.zeros((len(skin), len(names) - skin.shape[1]))], axis=1)
    return m.write_rig(scene, base_dir, None, joint_world, skin, names, parents)
