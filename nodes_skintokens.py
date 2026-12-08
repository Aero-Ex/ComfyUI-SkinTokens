from io import BytesIO

from typing_extensions import override

import folder_paths
from comfy_api.latest import ComfyExtension, IO, Types

from .skintokens.pipeline import load_skintokens, rig
from .skintokens.tokenizer import STYLES

SkinTokensModel = IO.Custom("SKINTOKENS_MODEL")


class SkinTokensModelLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SkinTokensModelLoader",
            display_name="Load SkinTokens Model",
            category="loaders",
            description="Loads a converted SkinTokens checkpoint from models/checkpoints.",
            inputs=[IO.Combo.Input("model_name", options=folder_paths.get_filename_list("checkpoints"))],
            outputs=[SkinTokensModel.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model_name) -> IO.NodeOutput:
        return IO.NodeOutput(load_skintokens(folder_paths.get_full_path_or_raise("checkpoints", model_name)))


class SkinTokensGenerator(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SkinTokensGenerator",
            display_name="SkinTokens Rig Generator",
            category="3d",
            description="Generates a skeleton and skin weights for a character mesh and returns it as a rigged GLB. "
                        "Materials, textures and the node hierarchy of glTF input are kept.",
            inputs=[
                SkinTokensModel.Input("model"),
                IO.MultiType.Input("model_3d", types=[IO.Mesh, IO.File3DGLB, IO.File3DGLTF, IO.File3DOBJ, IO.File3DSTL, IO.File3DAny],
                                   tooltip="Mesh or 3D file (GLB, GLTF, OBJ, STL), e.g. from Load 3D."),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Int.Input("num_beams", default=10, min=1, max=20),
                IO.Int.Input("top_k", default=5, min=1, max=200),
                IO.Float.Input("top_p", default=0.95, min=0.1, max=1.0, step=0.01),
                IO.Float.Input("temperature", default=1.0, min=0.1, max=2.0, step=0.1),
                IO.Float.Input("repetition_penalty", default=2.0, min=0.5, max=3.0, step=0.1),
                IO.Boolean.Input("use_skeleton", default=False,
                                 tooltip="Keep the skeleton of an already skinned model and only predict new skin weights."),
                IO.Combo.Input("bone_names", options=["articulated", "mixamo", "ue5", "vroid"], default="articulated",
                               tooltip="Naming convention for a generated skeleton; ue5 also adds a root bone, vroid names extra chains J_Sec_*."),
                IO.Boolean.Input("postprocess", default=False, tooltip="Multiply the weights by inverse geodesic distance to each joint."),
                IO.Combo.Input("skeleton_style", options=list(STYLES), default="articulation",
                               tooltip="Rig style the model imitates: articulation (detailed humanoid with fingers, best for mixamo/ue5 names), "
                                       "vroid (anime avatar, can add hair and skirt bones), rignet (simpler game-asset rig, usually no fingers)."),
            ],
            outputs=[IO.File3DGLB.Output(display_name="model_3d")],
        )

    @classmethod
    def execute(cls, model, model_3d, seed, num_beams, top_k, top_p, temperature, repetition_penalty, use_skeleton, bone_names, postprocess,
                skeleton_style) -> IO.NodeOutput:
        glb = rig(model, model_3d, seed, num_beams, top_k, top_p, temperature, repetition_penalty, use_skeleton, bone_names, postprocess, skeleton_style)
        return IO.NodeOutput(Types.File3D(BytesIO(glb), file_format="glb"))


class SkinTokensExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [SkinTokensModelLoader, SkinTokensGenerator]


async def comfy_entrypoint() -> SkinTokensExtension:
    return SkinTokensExtension()
