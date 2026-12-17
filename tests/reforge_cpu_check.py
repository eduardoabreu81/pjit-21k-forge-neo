"""reForge CPU check of the P-JiT 21K port, with toy models (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import json
import os
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
from modules import initialize  # noqa: E402

initialize.imports()  # the WebUI's import order (its modules import each other)
from modules import shared, shared_init  # noqa: E402

shared_init.initialize()  # the WebUI's options, as at startup (no model loads)
import comfy.model_detection  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.text_encoders.qwen35 as comfy_qwen35  # noqa: E402
import numpy as np  # noqa: E402
from modules import sd_schedulers  # noqa: E402
from modules_forge import families, native_pipeline, role_loader, sampling_host  # noqa: E402

from forge_pjit import reforge, reforge_model  # noqa: E402
from forge_pjit.native import guidance, kernels, noise, pixel_space, qwen35, scheduler, settings  # noqa: E402
from forge_pjit.native.detect import detect  # noqa: E402
from forge_pjit.native.text_layout import TEMPLATE, TEXT_LAYERS  # noqa: E402
from forge_pjit.native.transformer import TEXT_LEN, PJiTDiT  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def close(a, b, tolerance=2e-4):
    return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=tolerance, rtol=tolerance)


def off(a, b):
    return f"{(a.float() - b.float()).abs().max():.1e} of {b.abs().max():.1e}"


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
counts = len(comfy.supported_models.models)
reforge.apply()
reforge.apply()  # a UI reload imports the script again
check("the model is registered once", len(comfy.supported_models.models) == counts + 1)
check("the schedule is listed once", [x.label for x in sd_schedulers.schedulers].count("P-JiT") == 1)
check("the pipeline is wrapped once", not hasattr(native_pipeline.sample.__wrapped__, "__wrapped__"))
check("the setting is there, off", settings.OPTION in shared.opts.data_labels and not settings.linum_noise())

for name in ("pjit-21k", "pjit_21k_int8_convrot"):
    with open(os.path.join(EXT, "tests", "fixtures", f"{name}.shapes.json")) as f:
        header = json.load(f)
    real = {k: torch.empty(v["shape"], device="meta", dtype=torch.bfloat16) for k, v in header.items() if not k.endswith((".comfy_quant", ".weight_scale"))}
    config = comfy.model_detection.model_config_from_unet(real, "")
    check(f"{name} is a P-JiT", type(config).__name__ == reforge.FAMILY)
family = families.describe(config)
check("its family", (family.name, family.label, family.kind, family.sampling_mode, family.latent["channels"], family.latent["spatial"]) == ("PJiT", "P-JiT 21K", "image", "native", 3, 1))
check("no VAE file to choose", role_loader.pixel_space(family))
check("sampler and schedule are ones reForge runs", native_pipeline.check(family, "Euler", "P-JiT") is None)

# the captions: ComfyUI's tokenizer and Qwen3.5, tapped, against the extension's own tower (tested against transformers)
tokenizer = comfy_qwen35.tokenizer(model_type="qwen35_4b")()
inner = tokenizer.qwen35_4b.tokenizer


def token_ids(text):
    return [t[0] for t in tokenizer.tokenize_with_weights(text)["qwen35_4b"][0]]


p = types.SimpleNamespace(prompts=["  a red fox (leaping:1.3)\n", " ", "<|im_start|>odd"], negative_prompts=[""], hr_prompts=None)
reforge.plain_captions(p)
check("the chat template, thinking off", [token_ids(x) for x in p.prompts] == [inner.encode(TEMPLATE.format(x), add_special_tokens=False) for x in ("a red fox (leaping:1.3)", "", "<|im_start|>odd")])
TINY = dict(vocab_size=248320, hidden_size=32, intermediate_size=48, num_hidden_layers=32, num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8)
config = {k: v for k, v in TINY.items()}
encoder = comfy_qwen35.te(model_type="qwen35_4b")(device="cpu", dtype=torch.float32, model_options={"qwen35_4b_model_config": {**config, "mrope_section": [1, 1, 0]}})


class ZeroCentredNorm(torch.nn.Module):
    """Forge Neo's RMSNorm(add=True), which the extension's tower asks for."""

    def __init__(self, dim, eps, add=False, **kwargs):
        super().__init__()
        self.weight, self.eps, self.add = torch.nn.Parameter(torch.zeros(dim)), eps, add

    def forward(self, x):
        return torch.nn.functional.rms_norm(x, self.weight.shape, self.weight + 1.0 if self.add else self.weight, self.eps)


torch_norm, torch.nn.RMSNorm = torch.nn.RMSNorm, ZeroCentredNorm
try:
    tower = qwen35.Qwen35TextModel(TINY)
finally:
    torch.nn.RMSNorm = torch_norm
torch.manual_seed(0)
weights = {k: (torch.randn_like(v) * 0.2 + (1.0 if k.endswith("linear_attn.norm.weight") else 0.0)).float() for k, v in tower.state_dict().items()}
tower.load_state_dict(weights, strict=True)
missing, unexpected = encoder.qwen35_4b.transformer.load_state_dict(weights, strict=False)
check("the towers have the same weights", not unexpected and all(k.startswith("visual.") for k in missing), str(([k for k in missing if not k.startswith("visual.")] + unexpected)[:4]))
clip = types.SimpleNamespace(cond_stage_model=encoder)
reforge.read_captions(clip)
encoder.reset_clip_options()  # ComfyUI does before every prompt
text = "a fox leaps over a brook in the rain"
# ComfyUI normalizes the queries and keys of the linear layers without transformers' 1e-6, which a toy's short vectors show
qwen35.l2norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
with torch.inference_mode():
    out, _, extra = encoder.encode_token_weights(tokenizer.tokenize_with_weights(text))
    ids = torch.tensor([token_ids(text)])
    wanted = tower(ids, intermediate_output=list(TEXT_LAYERS), dtype=torch.float32)[1]
stream = reforge_model.caption_states(out, extra.get("attention_mask"))
check("the layers P-JiT reads, side by side", close(stream[:, :ids.shape[1]], wanted, 1e-3), off(stream[:, :ids.shape[1]], wanted))
check("zeros after the caption", stream.shape[1] == TEXT_LEN and not stream[:, ids.shape[1]:].any())
long = torch.randn(1, 3, 400, 32)
check("a long caption is cut", torch.equal(reforge_model.caption_states(long), long.transpose(1, 2).flatten(2)[:, :TEXT_LEN]))
try:
    reforge.read_captions(types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(qwen35_9b=1)))
    told = False
except RuntimeError as e:
    told = str(e) == reforge.WRONG_TE
check("another text encoder is explained", told)

# a toy P-JiT, loaded by ComfyUI as a file would be
torch.manual_seed(1)
toy = PJiTDiT(dim=256, num_heads=2, num_layers=3, refiner_blocks=1, ffn_hidden=320, refiner_ffn_hidden=160, adaln_rank=32, text_dim=96, bottleneck_dim=64)
with torch.no_grad():
    for parameter in toy.parameters():
        if parameter.ndim > 1:
            parameter.copy_(torch.randn_like(parameter) * 0.05)
weights = {k: v.clone() for k, v in toy.state_dict().items()}
reference = PJiTDiT(**detect(weights)).eval()
reference.load_state_dict(weights, strict=True)


def plain(x, sigma, text):
    """The extension's DiT on torch's own layers and attention."""
    comfy_attention, kernels._comfy_attention = kernels._comfy_attention, None
    try:
        with torch.inference_mode():
            return reference(x, sigma, text, transformer_options={})
    finally:
        kernels._comfy_attention = comfy_attention


def caption(length, seed):
    return torch.randn(1, 3, length, 32, generator=torch.Generator().manual_seed(seed))


def stacked(states, rows=1):
    states = states.transpose(1, 2).flatten(2)
    return torch.nn.functional.pad(states, (0, 0, 0, TEXT_LEN - states.shape[1])).expand(rows, -1, -1)


positive, negative = caption(20, 2), caption(6, 3)
STEPS, CFG = 6, 15.0
p = types.SimpleNamespace(seeds=[5, 6], width=96, height=64, extra_generation_params={}, scripts=None)
noises, empty = torch.randn(2, 3, 64, 96), torch.zeros(2, 3, 64, 96)


def plain_sample(p, family, unet, scheduled, latent, steps, cfg, sampler, scheduler, denoise=1.0, noise=None, mask=None, rows=None):
    """native_pipeline.sample without the prompt schedules: ComfyUI's guider and sampler on two encoded prompts."""
    sigmas = native_pipeline.sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=denoise)
    used.append(noise)
    return sampling_host.sample_native(unet, [[positive, {}]], [[negative, {}]], latent, seed=p.seeds[0], sampler=sampler, steps=steps, scheduler=scheduler, sigmas=sigmas,
                                       cfg=cfg, noise=noise)


used = []
sample = reforge.wrap_sample(plain_sample)


def like_forge_neo(x, sigmas, scale, dtype):
    """Forge Neo's path, as in test_transformer.py, where it gives upstream's pictures: Euler, the state the model saw, APG."""
    guide, n = guidance.Guidance(dtype), x.shape[0]
    for a, b in zip(sigmas[:-1], sigmas[1:]):
        t = a.expand(n)
        seen = guidance.round_state(x, dtype)
        shown = seen.to(dtype)
        cond = seen - a * plain(shown.float(), t, stacked(positive, n)).float()
        if scale != 1.0:
            uncond = seen - a * plain(shown.float(), t, stacked(negative, n)).float()
            denoised = x - guide({"input": x, "cond": x - cond, "cond_scale": scale, "sigma": t, "cond_denoised": cond, "uncond_denoised": uncond})
        else:
            denoised = cond
        x = x + (x - denoised) / a * (b - a)
    return x * pixel_space.NOISE_SCALE


unet = comfy.sd.load_diffusion_model_state_dict(dict(weights), model_options={"dtype": torch.float32})
model = unet.model
check("ComfyUI builds the extension's model", type(model).__name__ == "PJiTModel" and type(model.diffusion_model).__name__ == "ComfyPJiTDiT")
loaded = model.diffusion_model.state_dict()
check("every weight arrived", loaded.keys() == weights.keys() and all(torch.equal(loaded[k].float(), weights[k]) for k in weights))
sigma = torch.tensor([0.7, 0.3])
with torch.inference_mode():
    ours = model.diffusion_model(noises, sigma, stacked(positive, 2), transformer_options={})
wanted = plain(noises, sigma, stacked(positive, 2))
check("ComfyUI's layers and attention give the same velocity", close(ours, wanted) and wanted.abs().max() > 1e-2, off(ours, wanted))
grid = scheduler.schedule(STEPS)
result = sample(p, family, unet, None, empty, STEPS, CFG, "euler", "pjit", 1.0, noise=noises)
wanted = like_forge_neo(noises, grid, CFG, torch.float32)
check("text to image, a batch of 2, under APG", close(result, wanted, 2e-3), off(result, wanted))
again = sample(p, family, unet, None, empty, STEPS, CFG, "euler", "pjit", 1.0, noise=noises)
check("the momentum starts over with every pass", torch.equal(result, again))
check("the loaded model keeps no guidance", "sampler_cfg_function" not in unet.model_options)
result = sample(p, family, unet, None, empty, STEPS, 1.0, "euler", "pjit", 1.0, noise=noises)
check("CFG 1", close(result, like_forge_neo(noises, grid, 1.0, torch.float32), 2e-3))
picture = torch.rand(2, 3, 64, 96) * 2 - 1
part = native_pipeline.sample_sigmas(p, family, unet, picture, STEPS, "euler", "pjit", denoise=0.3)
check("the schedule for a denoising of 0.3", torch.equal(part, scheduler.schedule(int(STEPS / 0.3))[-STEPS - 1:]))
result = sample(p, family, unet, None, picture, STEPS, CFG, "euler", "pjit", 0.3, noise=noises)
wanted = like_forge_neo(part[0] * noises + (1 - part[0]) * picture / pixel_space.NOISE_SCALE, part, CFG, torch.float32)
check("image to image", close(result, wanted, 2e-3), off(result, wanted))
format_ = unet.get_model_object("latent_format")
shown = np.asarray(native_pipeline.preview_images(format_.process_in(picture[:1]), format_)[0]).astype(float)
check("the live preview is the picture", abs(shown - ((picture[0].permute(1, 2, 0).numpy() + 1) / 2 * 255)).max() <= 1.01)

# bf16: the step is taken from the state the model saw
half = comfy.sd.load_diffusion_model_state_dict(dict(weights), model_options={"dtype": torch.bfloat16}).model
half.model_config.manual_cast_dtype = None  # as on a GPU with bf16; on the CPU ComfyUI computes in fp32
state, velocity = torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8)
wanted = state.to(torch.bfloat16).float() - 0.5 * velocity
check("bf16 steps from the rounded state", torch.equal(half.model_sampling.calculate_denoised(torch.tensor([0.5]), velocity, state), wanted)
      and torch.equal(model.model_sampling.calculate_denoised(torch.tensor([0.5]), velocity, state), state - 0.5 * velocity))

# Linum's noise
shared.opts.data[settings.OPTION] = True
small = torch.zeros(2, 3, 32, 32)
sample(p, family, unet, None, small, 1, 1.0, "euler", "pjit", 1.0)
check("the noise of Linum's GPU, one per seed", torch.equal(used[-1], torch.stack([noise.randn(s, (3, 32, 32)) for s in p.seeds])))
sample(p, family, unet, None, small[1:], 1, 1.0, "euler", "pjit", 1.0, rows=[1])
check("and for one picture of a batch", torch.equal(used[-1][0], noise.randn(6, (3, 32, 32))))
flux = types.SimpleNamespace(name="Flux2")
asked = []
can = reforge.wrap_can_parallel(lambda p, family, *a: asked.append(family.name) or True)
check("prompts that differ run one by one then, P-JiT's only", can(p, family) is False and can(p, flux) is True and asked == ["Flux2"])
shared.opts.data[settings.OPTION] = False
sample(p, family, unet, None, small, 1, 1.0, "euler", "pjit", 1.0)
check("reForge's own noise without the setting", used[-1] is None)

print("ALL OK" if ok else "SOMETHING FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)  # ComfyUI's patcher complains while Python shuts down
