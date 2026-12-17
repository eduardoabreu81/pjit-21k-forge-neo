# P-JiT 21K support for reForge (Panchovix)
# P-JiT as a ComfyUI model, for reForge's own loader and sampler: the extension's DiT (native/transformer.py) on ComfyUI's
# layers, sampling pixels, with the captions of ComfyUI's own Qwen3.5 4B.
# Imports ComfyUI: only reforge.py loads this module.

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.patcher_extension
import comfy.supported_models_base
import torch

from .native.guidance import round_state
from .native.pixel_space import NOISE_SCALE
from .native.transformer import TEXT_LEN, PJiTDiT

FAMILY = "PJiT"  # reForge names a family after its ComfyUI class


def caption_states(states: torch.Tensor, mask=None) -> torch.Tensor:
    """The states ComfyUI's encoder taps, [B, layers, T, D], as the DiT takes them: side by side, cut at TEXT_LEN tokens
    and zero-padded to it (where the DiT reads the caption's length from). The encoder is causal, so cutting the states is
    cutting the caption."""
    states = states.transpose(1, 2).flatten(2)
    if mask is not None:
        states = states * mask.to(states)[:, :, None]
    states = states[:, :TEXT_LEN]
    return torch.nn.functional.pad(states, (0, 0, 0, TEXT_LEN - states.shape[1]))


class PixelFormat(comfy.latent_formats.LatentFormat):
    """The "latent" is the picture over NOISE_SCALE, as on Forge Neo (native/pixel_space.py)."""
    latent_channels = 3
    spacial_downscale_ratio = 1
    latent_rgb_factors = [[NOISE_SCALE, 0.0, 0.0], [0.0, NOISE_SCALE, 0.0], [0.0, 0.0, NOISE_SCALE]]

    def __init__(self):
        self.scale_factor = 1.0 / NOISE_SCALE


class ComfyPJiTDiT(PJiTDiT):
    def __init__(self, dtype=None, **config):
        super().__init__(dtype=dtype, **config)
        self.dtype = dtype

    def forward(self, x, timestep, context, control=None, transformer_options={}, **kwargs):  # noqa: B006
        wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                                                            transformer_options)
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(super().forward, self, wrappers).execute(
            x, timestep, context, control, transformer_options, **kwargs)


def from_what_the_model_saw(sampling, dtype) -> None:
    """Upstream carries the state in fp32, shows it to the model in bf16 and takes the step from what it showed; ComfyUI
    would subtract the velocity from the fp32 state. The same as the engine's PixelPrediction on Forge Neo."""
    base = type(sampling)

    class PixelSampling(base):
        def calculate_denoised(self, sigma, model_output, model_input):
            return super().calculate_denoised(sigma, model_output, round_state(model_input, dtype()))

    sampling.__class__ = PixelSampling


class PJiTModel(comfy.model_base.BaseModel):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=ComfyPJiTDiT)
        # looked up per step: ComfyUI may settle the compute dtype after the model is built. The config, not the model:
        # a copy of the sampling must not copy the weights
        config, weights = self.model_config, self.get_dtype()
        from_what_the_model_saw(self.model_sampling, lambda: config.manual_cast_dtype or weights)

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        states = kwargs.get("cross_attn")
        if states is not None:
            out["c_crossattn"] = comfy.conds.CONDRegular(caption_states(states, kwargs.get("attention_mask")))
        return out


class PJiT(comfy.supported_models_base.BASE):
    unet_config = {"image_model": "pjit"}
    unet_extra_config = {}
    # a uniform grid without shift; the DiT multiplies the time by 1000 itself, so the timestep is the sigma
    sampling_settings = {"shift": 1.0, "multiplier": 1.0}
    latent_format = PixelFormat
    memory_usage_factor = 0.04  # Forge Neo's 0.02 (native/model.py): ComfyUI counts half as much per unit
    supported_inference_dtypes = [torch.bfloat16, torch.float32]
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return PJiTModel(self, device=device)

    def clip_target(self, state_dict={}):  # noqa: B006
        return None
