"""Train a Deadlock style LoRA for FLUX 3 Image Klein (5.6B), the stronger model that replaces SDXL for portraits.

    python src/train_flux3_lora.py captions      Qwen3-VL-4B (FLUX 3's own text encoder, it can see images) writes a
                                             full scene caption of every training image (flux3_lora/captions.json)
    python src/train_flux3_lora.py cache [--res=1024] [--crops=3]
                                             crops -> VAE latents, captions -> Qwen3-VL embeddings (flux3_lora/cache.pt)
    python src/train_flux3_lora.py train [--steps=2000] [--rank=32] [--lr=1e-4] [--save=250] [--resume=step250]
    add --v2 to any stage for the second version (flux3_lora_v2/): only the 36 renders, their transparent corners
    filled with their own backdrop colours instead of white, short captions of the character only (so the LoRA has
    to learn the lighting, colours and backdrops itself), full-portrait crops.

Data: the 36 renders of the non-test heroes (renders/, as for the SDXL LoRA) + 16 pieces of official key art and
splashes (renders_extra/train/). The 8 test heroes are never seen. Every caption starts with the trigger TRIGGER and
the kind of picture (3D render on white, or painted key art), then describes the full scene, because FLUX 3 is trained
on long captions: what the caption names, the LoRA does not have to memorise, so it learns the style.

Training follows the model card: LoRA on the base (undistilled) checkpoint, then used with the distilled one for fast
generation. Rectified flow: x_t = (1 - s) x0 + s noise, the transformer predicts the velocity noise - x0, with s drawn
from a logit-normal shifted by the same 6.93 shift the scheduler uses. Base weights are stored in fp8 and computed in
bf16 (as in generation), the LoRA weights train in fp32, gradient checkpointing keeps the activations small.
Valve's art, the cache and the LoRA (flux3_lora/) stay out of the repo.
"""
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import torch

HERE = Path(__file__).resolve().parent.parent   # the project folder (the scripts live in src/)
BASE = HERE / "models" / "flux3_base"
V2 = "--v2" in sys.argv        # v2: renders only, coloured backdrops, character-only captions, full-portrait crops
OUT = HERE / "loras" / ("flux3_v2" if V2 else "flux3")
TRIGGER = "dlkstyle"
TEST_HEROES = ["Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"]   # as in heroes.py
SHIFT = 6.93
KIND = {"render": f"{TRIGGER} 3D hero render from the video game Deadlock, on a plain white background.",
        "art": f"{TRIGGER} painted key art from the video game Deadlock."}
ASK = ("Describe this picture as one detailed paragraph (120 to 200 words) for an image generator. Describe the "
       "character(s): body, face, hair, clothes and colours, what each hand holds and how, weapons and props, pose, "
       "framing; then the background and the lighting. Do not describe the art style and do not use any names.")
PREFIX2 = f"{TRIGGER}, a Deadlock hero."
ASK2 = ("Describe only the character in this picture, in one paragraph of 50 to 90 words, for an image generator: "
        "gender, apparent age and build, skin, face, hair, clothes and armour, what each hand holds and how, weapons "
        "and props, pose and framing (how much of the body is shown). Do not describe the background, the lighting, "
        "the colour palette or the art style, and do not use any names.")


def free():
    gc.collect(); torch.cuda.empty_cache()


def images():
    """(key, path, kind, hint) for every training image; hint = the short wiki caption of the hero when we have one."""
    hints = json.loads((HERE / "loras" / "sdxl" / "captions.json").read_text(encoding="utf-8"))
    out = []
    for f in sorted((HERE / "data" / "deadlock" / "renders").glob("*.png")):
        if f.stem not in TEST_HEROES:
            out.append((f.stem, f, "render", hints.get(f.stem, "")))
    for f in ([] if V2 else sorted((HERE / "data" / "deadlock" / "renders_extra" / "train").glob("*.png"))):
        hero = f.stem.rsplit(" ", 1)[0]
        out.append((f.stem, f, "art", hints.get(hero, "")))
    return out


def backdrop_fill(im):
    """RGBA -> RGB: transparent pixels take a blurred continuation of the render's own painted backdrop."""
    import numpy as np
    from PIL import Image, ImageFilter
    a = np.asarray(im, dtype=np.float32) / 255
    pre = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]])
    small = Image.fromarray((pre * 255).astype(np.uint8), "RGBA").resize((64, 64 * im.height // im.width), Image.BOX)
    field = np.zeros_like(np.asarray(small, dtype=np.float32))
    for r in (2, 4, 8, 16):              # wider and wider blur fills the holes far from the painting
        b = np.asarray(small.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32)
        field = np.where(field[..., 3:] < 8, b, field)
    rgb = field[..., :3] / np.maximum(field[..., 3:], 1) * 255 * 0.85      # a bit darker than the backdrop
    fill = Image.fromarray(rgb.clip(0, 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(3))
    fill = fill.resize(im.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(im.width / 200))
    out = Image.composite(im.convert("RGB"), fill, im.getchannel("A"))
    return out


def load_rgb(path, kind):
    from PIL import Image
    im = Image.open(path)
    if V2:                     # square canvas around the render, empty parts painted in the backdrop colours
        im = im.convert("RGBA")
        side = max(im.size)
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        sq.paste(im, ((side - im.width) // 2, 0))
        return backdrop_fill(sq)
    if kind == "render":       # transparent edges -> white, cropped to the painted part
        im = im.convert("RGBA")
        im = im.crop(im.getchannel("A").getbbox())
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def captions():
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(BASE / "text_encoder")
    vl = Qwen3VLForConditionalGeneration.from_pretrained(BASE / "text_encoder", dtype=torch.bfloat16).to("cuda")
    path = OUT / "captions.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    OUT.mkdir(exist_ok=True)
    for key, f, kind, hint in images():
        if key in done:
            continue
        im = load_rgb(f, kind)
        im.thumbnail((768, 768))
        text = (ASK2 if V2 else ASK) + (f"\nFor reference, the wiki describes this character as: {hint.split(', ', 1)[-1]}" if hint else "")
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = vl.generate(**inp, max_new_tokens=200 if V2 else 350, do_sample=False, repetition_penalty=1.05)
        desc = " ".join(proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).split())
        done[key] = f"{PREFIX2} {desc}" if V2 else f"{KIND[kind]} {desc}"
        print(key, "->", len(desc.split()), "words", flush=True)
        path.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")


def crops(im, n, res, rng):
    """First crop = the whole picture padded to a square (keeps full-body framing), then random square crops; random flip."""
    from PIL import Image
    if V2:                     # full portrait, its mirror, and a top-anchored 85% crop that keeps the head
        s = int(im.width * 0.85)
        top = im.crop(((im.width - s) // 2, 0, (im.width + s) // 2, s))
        full = im.resize((res, res), Image.LANCZOS)
        return [full, full.transpose(Image.FLIP_LEFT_RIGHT), top.resize((res, res), Image.LANCZOS)][:n]
    side = max(im.size)
    pad = Image.new("RGB", (side, side), im.getpixel((0, 0)))
    pad.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    out = [pad.resize((res, res), Image.LANCZOS)]
    s0 = min(im.size)
    for _ in range(n - 1):
        s = int(s0 * rng.uniform(0.8, 1.0))
        l, t = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
        out.append(im.crop((l, t, l + s, t + s)).resize((res, res), Image.LANCZOS))
    return [c.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else c for c in out]


@torch.no_grad()
def cache(res, n_crops):
    import numpy as np
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from diffusers import AutoencoderKLFlux2
    from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep, Flux3VaeEncoderStep
    caps = json.loads((OUT / "captions.json").read_text(encoding="utf-8"))
    rows = images()
    proc = AutoProcessor.from_pretrained(BASE / "text_encoder")
    te = Qwen3VLForConditionalGeneration.from_pretrained(BASE / "text_encoder", dtype=torch.bfloat16).to("cuda")
    embeds = {k: Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(te, proc, caps[k], device="cuda")[0].cpu()
              for k, *_ in rows}
    del te; free()
    vae = AutoencoderKLFlux2.from_pretrained(BASE / "vae", torch_dtype=torch.float32).to("cuda")
    mean = vae.bn.running_mean.view(1, -1, 1, 1).cuda()
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).cuda()
    rng, items = random.Random(0), []
    for key, f, kind, _ in rows:
        for c in crops(load_rgb(f, kind), n_crops, res, rng):
            x = torch.from_numpy(np.array(c)).permute(2, 0, 1)[None].float().div(127.5).sub(1).cuda()
            lat = Flux3VaeEncoderStep._patchify_latents(vae.encode(x).latent_dist.mode())
            items.append({"key": key, "latent": ((lat - mean) / std)[0].to(torch.bfloat16).cpu()})
        print(key, len(items), flush=True)
    torch.save({"items": items, "embeds": embeds, "res": res}, OUT / "cache.pt")


def train(steps, rank, lr, save_every, test=False, resume=None):
    from diffusers import Flux3Transformer2DModel
    from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    data = torch.load(OUT / "cache.pt")
    items, embeds, res = data["items"], data["embeds"], data["res"]
    tr = Flux3Transformer2DModel.from_pretrained(BASE / "transformer", torch_dtype=torch.bfloat16)
    tr.requires_grad_(False)
    tr.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                              target_modules=["to_q", "to_k", "to_v", "to_out.0", "linear_in", "linear_out"]))
    start = 0
    if resume:                         # continue from a saved checkpoint (fresh optimizer, short warm-up again)
        from diffusers.loaders.lora_pipeline import Flux3LoraLoaderMixin
        from peft.utils import set_peft_model_state_dict
        sd = Flux3LoraLoaderMixin.lora_state_dict(OUT / resume)
        sd = sd[0] if isinstance(sd, tuple) else sd
        set_peft_model_state_dict(tr, {k.removeprefix("transformer."): v for k, v in sd.items()})
        start = int(resume.removeprefix("step"))
        print("resumed from", resume, flush=True)
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    tr.enable_gradient_checkpointing()
    tr.to("cuda").train()
    print(f"{len(items)} crops, {sum(p.numel() for p in params) / 1e6:.1f}M LoRA parameters, "
          f"GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB after load", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    side = res // 16
    img_ids = _prepare_image_ids(side, side, 0.5).cuda()
    rng, gen = random.Random(start), torch.Generator().manual_seed(start)
    log = json.loads((OUT / "train_log.json").read_text())["log"] if resume else []
    losses, t0 = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(start + 1, steps + 1):
        it = items[rng.randrange(len(items))]
        x0 = it["latent"][None].cuda().float().flatten(2).transpose(1, 2)      # (1, seq, C) tokens
        emb = embeds[it["key"]][None].cuda()
        txt_ids = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1),
                                       torch.arange(emb.shape[1])).float().cuda()
        noise = torch.randn(x0.shape, generator=gen).cuda()
        u = torch.sigmoid(torch.randn(1, generator=gen)).cuda()               # logit-normal, then the 6.93 shift
        s = SHIFT * u / (1 + (SHIFT - 1) * u)
        xt = (1 - s) * x0 + s * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = tr(hidden_states=xt.to(torch.bfloat16), encoder_hidden_states=emb, timestep=s.to(torch.bfloat16),
                   img_ids=img_ids, txt_ids=txt_ids, return_dict=False)[0]
        loss = torch.nn.functional.mse_loss(v.float(), noise - x0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        losses.append(loss.item())
        if test or step % 25 == 0:
            el = time.time() - t0
            row = {"step": step, "loss": round(sum(losses) / len(losses), 4), "s_per_step": round(el / (step - start), 2),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            log.append(row); losses = []
            print(row, f"eta {(steps - step) * el / (step - start) / 60:.0f} min", flush=True)
        if not test and (step % save_every == 0 or step == steps):
            from diffusers.loaders.lora_pipeline import Flux3LoraLoaderMixin
            sd = get_peft_model_state_dict(tr)
            Flux3LoraLoaderMixin.save_lora_weights(OUT / f"step{step}", transformer_lora_layers=sd)
            (OUT / "train_log.json").write_text(json.dumps({"rank": rank, "lr": lr, "steps": steps, "res": res,
                                                            "log": log}, indent=1))
            print("saved", OUT / f"step{step}", flush=True)


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--") and "=" in a)
    stage = sys.argv[1]
    if stage == "captions":
        captions()
    elif stage == "cache":
        cache(int(opts.get("res", 1024)), int(opts.get("crops", 3)))
    elif stage in ("train", "test"):
        train(int(opts.get("steps", 10 if stage == "test" else 2000)), int(opts.get("rank", 32)),
              float(opts.get("lr", 1e-4)), int(opts.get("save", 250)), test=stage == "test", resume=opts.get("resume"))
