"""Train a style LoRA for SDXL on the official hero renders, so portraits look like the game.

    python src/train_lora.py captions        Qwen3-4B turns each hero's wiki "Appearance" section into a short caption
    python src/train_lora.py cache           crops of each render -> VAE latents + text embeddings (lora/cache.pt)
    python src/train_lora.py train [--steps=1500] [--rank=16] [--lr=1e-4] [--res=1024]

Only the 36 non-test heroes are used: the renders of the 8 hidden test heroes stay unseen, so portraits.py can still use
them to measure the style. Every caption starts with the trigger word TRIGGER, followed by a description in the same
format as the portrait prompts, so the LoRA learns the look while the caption carries the content.
LoRA = small low-rank matrices added to the attention layers of the UNet; the 2.6B base weights stay frozen.
The renders are Valve's art (renders/): keep them, the cache and the LoRA out of the repo.
"""
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")   # flash attention on AMD, as in heroes.py
import torch

HERE = Path(__file__).resolve().parent.parent   # the project folder (the scripts live in src/)
OUT = HERE / "loras" / "sdxl"
TRIGGER = "dlkstyle"
TEST_HEROES = ["Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"]   # as in heroes.py
CROPS = 6                  # random square crops (+ random flip) per render
SHORTEN = ("Rewrite this character description as an image prompt: a comma-separated list of at most 40 words. Keep only "
           "what can be seen (gender, body, face, hair, clothes, colours, weapon, companion). No names, no story.\n\n")


def clean(text):
    text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"<ref.*?</ref>|<[^>]+>", " ", text, flags=re.S)
    text = re.sub(r"\[\[(File|Image):[^\]]*\]\]", "", text)
    text = re.sub(r"\[\[[^\]]*\|([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)
    return " ".join(text.replace("'''", "").replace("''", "").split())


def train_heroes():
    return [f.stem for f in sorted((HERE / "data" / "deadlock" / "renders").glob("*.png")) if f.stem not in TEST_HEROES]


def captions():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pages = {}
    for line in open(HERE / "data" / "deadlock" / "pages.jsonl", encoding="utf-8"):
        p = json.loads(line)
        pages[p["title"]] = p
    tok = AutoTokenizer.from_pretrained(HERE / "models" / "qwen3_4b")
    model = AutoModelForCausalLM.from_pretrained(HERE / "models" / "qwen3_4b", dtype=torch.bfloat16).to("cuda")
    out = {}
    for name in train_heroes():
        title = name.replace(" and ", " & ")
        for t in (title + "/Lore", title):
            m = re.search(r"==+ *(Appearance|Design)[^=]*==+\n(.*?)(?=\n==[^=]|\Z)", pages.get(t, {}).get("wikitext", ""), re.S)
            if m:
                break
        text = clean(m.group(2))[:2000]
        msgs = [{"role": "user", "content": SHORTEN + text}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to("cuda")
        gen = model.generate(ids, max_new_tokens=100, do_sample=False)
        short = re.sub(r"\s+", " ", tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)).strip(" .")
        out[name] = f"{TRIGGER}, {short}"
        print(name, "->", out[name], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "captions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def crops(im, n, res, rng):
    """n random square crops of the painted part of a render (transparent edges -> white), resized to res."""
    from PIL import Image
    im = im.convert("RGBA")
    im = im.crop(im.getchannel("A").getbbox())
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    out, s0 = [], min(im.size)
    for _ in range(n):
        s = int(s0 * rng.uniform(0.75, 1.0))
        l, t = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
        c = im.crop((l, t, l + s, t + s)).resize((res, res), Image.LANCZOS)
        out.append(c.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else c)
    return out


@torch.no_grad()
def cache(res):
    import numpy as np
    from PIL import Image
    from diffusers import StableDiffusionXLPipeline
    caps = json.loads((OUT / "captions.json").read_text(encoding="utf-8"))
    pipe = StableDiffusionXLPipeline.from_pretrained(HERE / "models" / "sdxl", torch_dtype=torch.float16, variant="fp16", unet=None)
    pipe.to("cuda")
    pipe.vae.to(torch.float32)          # the SDXL VAE gives NaNs in fp16
    rng = random.Random(0)
    items = []
    for name in train_heroes():
        pe, _, pooled, _ = pipe.encode_prompt(caps[name], device="cuda", do_classifier_free_guidance=False)
        for c in crops(Image.open(HERE / "data" / "deadlock" / "renders" / f"{name}.png"), CROPS, res, rng):
            x = torch.from_numpy(np.array(c)).permute(2, 0, 1)[None].float().div(127.5).sub(1).to("cuda")
            lat = pipe.vae.encode(x).latent_dist.sample() * pipe.vae.config.scaling_factor
            items.append({"latent": lat[0].half().cpu(), "embeds": pe[0].cpu(), "pooled": pooled[0].cpu()})
        print(name, len(items), flush=True)
    torch.save({"items": items, "res": res}, OUT / "cache.pt")


def train(steps, rank, lr, save_every=500):
    from diffusers import DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    data = torch.load(OUT / "cache.pt")
    items, res = data["items"], data["res"]
    noise_sched = DDPMScheduler.from_pretrained(HERE / "models" / "sdxl", subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(HERE / "models" / "sdxl", subfolder="unet", torch_dtype=torch.float16, variant="fp16")
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()         # LoRA weights train in fp32, the frozen base stays fp16
    unet.enable_gradient_checkpointing()
    unet.to("cuda").train()
    print(f"{len(items)} training crops, {sum(p.numel() for p in params) / 1e6:.1f}M LoRA parameters", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))   # 100 warm-up steps, then constant
    scaler = torch.amp.GradScaler("cuda")
    time_ids = torch.tensor([[res, res, 0, 0, res, res]], dtype=torch.float16, device="cuda")
    rng, log, t0, losses = random.Random(0), [], time.time(), []
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        it = items[rng.randrange(len(items))]
        lat = it["latent"][None].to("cuda", torch.float16)
        noise = torch.randn_like(lat)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (1,), device="cuda")
        noisy = noise_sched.add_noise(lat, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, encoder_hidden_states=it["embeds"][None].to("cuda"),
                        added_cond_kwargs={"text_embeds": it["pooled"][None].to("cuda"), "time_ids": time_ids}).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        losses.append(loss.item())
        if step % 25 == 0:
            el = time.time() - t0
            row = {"step": step, "loss": round(sum(losses) / len(losses), 4), "s_per_step": round(el / step, 2),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            log.append(row); losses = []
            print(row, f"eta {(steps - step) * el / step / 60:.0f} min", flush=True)
        if step % save_every == 0 or step == steps:
            sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            StableDiffusionXLPipeline.save_lora_weights(OUT / f"step{step}", unet_lora_layers=sd)
            (OUT / "train_log.json").write_text(json.dumps({"rank": rank, "lr": lr, "steps": steps, "log": log}, indent=1))
            print("saved", OUT / f"step{step}", flush=True)


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--") and "=" in a)
    stage = sys.argv[1]
    if stage == "captions":
        captions()
    elif stage == "cache":
        cache(int(opts.get("res", 1024)))
    elif stage == "train":
        train(int(opts.get("steps", 1500)), int(opts.get("rank", 16)), float(opts.get("lr", 1e-4)))
