# P-JiT 21K support for reForge (Panchovix)
# reForge loads and samples on ComfyUI's code, which has Qwen3.5 4B but not P-JiT. This module adds the model
# (reforge_model.py) to ComfyUI's list and to reForge's families, the "P-JiT" schedule type, and what reForge's pipeline
# has no hook for: the layers the captions are read from, adaptive projected guidance (native/guidance.py) and the noise
# of Linum's GPU (native/noise.py).
# All in memory, before any model loads; no reForge file is edited. Every wrapper hands anything that is not P-JiT to the
# original function untouched.

import functools
import importlib
import inspect

import torch

from .native import detect, noise, scheduler, settings
from .native.guidance import Guidance
from .native.text_layout import TEMPLATE, TEXT_LAYERS

TAG = "[P-JiT]"
FAMILY = "PJiT"
TEXT_ENCODER = "qwen35_4b"
# ComfyUI hands out the states that enter a layer, Linum's encoder those that leave it
TAPS = [layer + 1 for layer in TEXT_LAYERS]
WRAPPED = "_pjit_wrapped"  # the functions wrapped in a module, kept there: a UI reload imports the script again
WRONG_TE = ("[P-JiT] P-JiT 21K needs the Qwen3.5 4B text encoder, and another one is loaded (the 9B of MOSS-Image will not "
            "do): put qwen3.5_4b_int8_convrot.safetensors or qwen3.5_4b_bf16.safetensors in models/text_encoders and "
            "choose it in the Text Encoder setting")
HINTS = {
    "label": "P-JiT 21K",
    "kind": "image",
    # no emphasis, as on Forge Neo: brackets and weights in the prompt reach the text encoder as written
    "text_route": "literal",
    "size_multiple": 1,  # the DiT fills a size up to its patches itself
    "defaults": {"steps": 50, "cfg": 15.0, "sampler": "euler", "scheduler": scheduler.NAME},
    "roles": {"text_encoder": "qwen3.5_4b_int8_convrot"},
}
REQUIRED = {
    "comfy.conds": ("CONDRegular",),
    "comfy.latent_formats": ("LatentFormat",),
    "comfy.ldm.modules.attention": ("optimized_attention",),
    "comfy.model_base": ("BaseModel", "ModelType"),
    "comfy.model_detection": ("detect_unet_config",),
    "comfy.patcher_extension": ("WrapperExecutor", "WrappersMP", "get_all_wrappers"),
    "comfy.samplers": ("SCHEDULER_HANDLERS", "SCHEDULER_NAMES", "SchedulerHandler"),
    "comfy.supported_models": ("models",),
    "comfy.text_encoders.qwen35": ("QWEN35_MODELS", "Qwen35ClipModel"),
    "modules.sd_schedulers": ("Scheduler", "schedulers", "schedulers_map"),
    "modules_forge.family_hints": ("HINTS", "CLIPTYPE"),
    "modules_forge.native_pipeline": ("generate", "sample"),
}


def available() -> bool:
    try:
        import comfy.model_detection  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
        import modules_forge.native_pipeline  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")
    if not problems:
        import comfy.text_encoders.qwen35

        from modules_forge import native_pipeline

        if TEXT_ENCODER not in comfy.text_encoders.qwen35.QWEN35_MODELS:
            problems.append("ComfyUI has no Qwen3.5 4B text encoder")
        taken = inspect.signature(inspect.unwrap(native_pipeline.sample)).parameters
        problems += [f"modules_forge.native_pipeline.sample takes no {n}" for n in ("unet", "latent", "noise", "rows") if n not in taken]
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"          {problem}")


def is_pjit(family) -> bool:
    return getattr(family, "name", None) == FAMILY


# --- the model and the schedule ---------------------------------------------------------------------------------------


def wrap_detection(original):
    @functools.wraps(original)
    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        config = detect.detect(state_dict, key_prefix)
        return config if config is not None else original(state_dict, key_prefix, *args, **kwargs)

    return detect_unet_config


def register_model() -> None:
    import comfy.supported_models
    from modules_forge import family_hints

    from . import reforge_model

    models = comfy.supported_models.models
    models[:] = [m for m in models if m.__name__ != FAMILY] + [reforge_model.PJiT]
    family_hints.HINTS[FAMILY] = HINTS
    # ComfyUI's plain Qwen3.5: no type of its own, read_captions() picks the layers
    family_hints.CLIPTYPE[FAMILY] = "STABLE_DIFFUSION"


def register_schedule() -> None:
    """The P-JiT schedule in ComfyUI's table and in reForge's Schedule type list."""
    import comfy.samplers
    from modules import sd_schedulers, shared

    name, label = scheduler.NAME, scheduler.LABEL
    comfy.samplers.SCHEDULER_HANDLERS[name] = comfy.samplers.SchedulerHandler(
        lambda model_sampling, steps: scheduler.schedule(int(steps)))
    if name not in comfy.samplers.SCHEDULER_NAMES:
        comfy.samplers.SCHEDULER_NAMES.append(name)
    if label in sd_schedulers.schedulers_map:
        return
    entry = sd_schedulers.Scheduler(name, label, scheduler.sigmas, aliases=list(scheduler.ALIASES))
    every = getattr(sd_schedulers, "all_schedulers", None)
    if isinstance(every, list) and every is not sd_schedulers.schedulers:
        every.append(entry)
    if label not in (getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []):
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({key: entry for key in (name, label, *scheduler.ALIASES)})


# --- the captions -----------------------------------------------------------------------------------------------------


def read_captions(clip) -> None:
    """Makes ComfyUI's Qwen3.5 4B hand out the layers P-JiT reads; it stays so for as long as it is loaded."""
    encoder = getattr(clip.cond_stage_model, TEXT_ENCODER, None)
    if encoder is None:
        raise RuntimeError(WRONG_TE)
    encoder.layer, encoder.layer_idx = list(TAPS), None
    encoder.options_default = (encoder.layer, encoder.layer_idx, encoder.return_projected_pooled)


def plain_captions(p) -> None:
    """Qwen's template trims the message: a blank prompt is the empty one, as upstream's negative prompt. A caption that
    holds a turn of its own would reach ComfyUI's tokenizer without the template, so it gets the template here."""
    for name in ("prompts", "negative_prompts", "hr_prompts", "hr_negative_prompts"):
        prompts = getattr(p, name, None)
        if isinstance(prompts, list):
            prompts[:] = [x if not isinstance(x, str) else TEMPLATE.format(x.strip()) if x.strip().startswith("<|im_start|>")
                          else x.strip() for x in prompts]


# --- reForge's pipeline -----------------------------------------------------------------------------------------------


def wrap_generate(original):
    @functools.wraps(original)
    def generate(p, *args, **kwargs):
        if is_pjit(p.sd_model.family):
            read_captions(p.sd_model.forge_objects.clip)
            plain_captions(p)
        return original(p, *args, **kwargs)

    return generate


def guided(unet):
    """The unet under adaptive projected guidance, with a momentum of its own."""
    unet = unet.clone()
    unet.set_model_sampler_cfg_function(Guidance(unet.model.get_dtype_inference()))
    return unet


def linum_noise(seeds, latent, rows=None) -> torch.Tensor:
    """The pass's noise as the GPU P-JiT was trained on draws it, one picture per seed."""
    seeds = list(seeds) if rows is None else [seeds[row] for row in rows]
    return torch.stack([noise.randn(seed, tuple(latent.shape[1:])) for seed in seeds[:latent.shape[0]]])


def wrap_sample(original):
    """A pass of reForge's native sampling, with its own guidance and, when the setting asks for it, Linum's noise."""
    signature = inspect.signature(original)

    @functools.wraps(original)
    def sample(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        values = bound.arguments
        if not is_pjit(values["family"]):
            return original(*args, **kwargs)
        values["unet"] = guided(values["unet"])
        if "noise" in signature.parameters and settings.linum_noise():
            values["noise"] = linum_noise(values["p"].seeds, values["latent"], values.get("rows"))
        return original(*bound.args, **bound.kwargs)

    return sample


def wrap_can_parallel(original):
    @functools.wraps(original)
    def can_parallel(p, family, *args, **kwargs):
        # several prompts at once draw their noise inside reForge's function: one by one when it is to be Linum's
        return False if is_pjit(family) and settings.linum_noise() else original(p, family, *args, **kwargs)

    return can_parallel


def wrap(module, name, wrapper) -> None:
    done = module.__dict__.setdefault(WRAPPED, {})
    if name not in done:
        done[name] = getattr(module, name)
        setattr(module, name, wrapper(done[name]))


def apply() -> None:
    import comfy.model_detection
    from modules_forge import native_pipeline

    register_model()
    register_schedule()
    settings.register()
    wrap(comfy.model_detection, "detect_unet_config", wrap_detection)
    wrap(native_pipeline, "generate", wrap_generate)
    wrap(native_pipeline, "sample", wrap_sample)
    if hasattr(native_pipeline, "sample_parallel_batch"):  # batches of different prompts sampled together
        wrap(native_pipeline, "sample_parallel_batch", wrap_sample)
    if hasattr(native_pipeline, "_can_parallel_batch"):
        wrap(native_pipeline, "_can_parallel_batch", wrap_can_parallel)
    print(f"{TAG} reForge: P-JiT 21K added (text to image, image to image)")
