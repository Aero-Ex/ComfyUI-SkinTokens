<p align="center">
  <img src="assets/skintokens-teaser.png" width="100%" alt="SkinTokens Teaser">
</p>

<div align="center">

# ComfyUI-SkinTokens

**Automatic skeleton and skin weights for 3D characters, native in ComfyUI**

[![ComfyUI](https://img.shields.io/badge/ComfyUI-compatible-green?logo=google-chrome&logoColor=white)](https://github.com/comfyanonymous/ComfyUI)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Weights-yellow)](https://huggingface.co/Aero-Ex/ComfyUI-SkinToken)
[![Discord](https://img.shields.io/badge/Discord-Join%20Server-7289da?logo=discord&logoColor=white)](https://discord.gg/tbcDMJPsr)

</div>

---

Give it a character mesh and get back a rigged GLB: a predicted skeleton plus skin weights, ready to pose and animate. This is a dependency-free port of [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens) by VAST-AI-Research that runs on ComfyUI's own model code. It needs no Blender, flash-attn, transformers or diffusers.

- **Any mesh in:** a `MESH` or a GLB, GLTF, OBJ or STL file, for example from **Load 3D**.
- **Your file out, rigged:** for glTF input only the skeleton and skin are added. Materials, textures, the node hierarchy and animations are kept.
- **Bring your own skeleton:** with `use_skeleton`, an already rigged model keeps its bones and only gets new skin weights.
- **Engine-ready names:** generated bones can be named for Mixamo, Unreal Engine 5 or VRoid.

## Quick start

1. Install with ComfyUI Manager (search `ComfyUI-SkinTokens`) or clone this repository into `ComfyUI/custom_nodes`. There are no extra Python requirements.
2. Download a checkpoint from [Aero-Ex/ComfyUI-SkinToken](https://huggingface.co/Aero-Ex/ComfyUI-SkinToken/tree/main/checkpoints) into `ComfyUI/models/checkpoints`.
3. Open `workflows/SkinTokens Rig.json` (Load 3D → SkinTokens Rig Generator → Save 3D Model), pick your mesh and run.

## Models

| File | Size | When to use |
| :--- | :--- | :--- |
| `skintokens_bf16.safetensors` | 1.09 GB | Full precision reference. |
| `skintokens_int8_convrot.safetensors` | 0.70 GB | LLM stored as INT8 with ConvRot. Smaller and slightly faster, same rig quality in our tests. |

A humanoid takes about 6–8 s on an RTX 4050 Laptop GPU (6 GB) with bf16 and about 10% less with int8.

## Nodes

| Node | Description |
| :--- | :--- |
| **Load SkinTokens Model** | Loads a SkinTokens checkpoint from `models/checkpoints`. |
| **SkinTokens Rig Generator** | Rigs a mesh or 3D file and outputs a GLB for **Save 3D Model** or **Preview 3D**. |

### Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `seed` | `0` | Seed for point sampling and token sampling. Try another seed if a skeleton comes out wrong. |
| `num_beams` | `10` | Beam-sampling width; `1` samples a single sequence. |
| `top_k` | `5` | Top-k sampling. |
| `top_p` | `0.95` | Nucleus sampling. |
| `temperature` | `1.0` | Sampling temperature. |
| `repetition_penalty` | `2.0` | Penalty on already generated tokens. |
| `use_skeleton` | `False` | Keep the skeleton of a skinned model and predict only new skin weights. |
| `bone_names` | `articulated` | Names for a generated skeleton: `articulated` (`bone_N`), `mixamo`, `ue5` (adds a `root` bone) or `vroid` (`J_Bip_*` body bones, extra hair and skirt chains as `J_Sec_*`). `mixamo` follows Mixamo's rig layout (joints without rest rotation, end joints at fingertips, head and toes), so Mixamo animations play on it directly; `vroid` also uses joints without rest rotation, as VRM does. |
| `postprocess` | `False` | Multiply weights by the inverse geodesic distance to each joint. |
| `skeleton_style` | `articulation` | Rig style the model imitates: `articulation` (detailed humanoid with fingers, best for `mixamo`/`ue5` names), `vroid` (anime avatar, can add hair and skirt bones, varies by seed) or `rignet` (simpler game-asset rig, usually no fingers). |

### Input notes

- Already skinned meshes are read at their bind pose. A mesh stored in a posed state is baked to that pose.
- FBX and Draco-compressed glTF are not supported. Convert them to a plain GLB first.

## 💖 Sponsor

If you find this useful, please star the repository and consider supporting future projects:
**[Sponsor Aero-Ex on GitHub](https://github.com/sponsors/Aero-Ex)**

## 🤝 Acknowledgements

Based on [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens) by VAST-AI-Research. Thanks to the authors for their work on automated 3D rigging and skinning. The original code and weights are MIT licensed.
