"""SDXL portraits for the heroes of a run + CLIP scores

python src/portraits.py final_s1    (default: llm prompt, 30 steps, lora 0.85, look v2, anatomy negatives)
options: --lora=none --lora_scale=0.7 --look=v1 --neg=none --hands=fix --style=ipa --scale=0.3
         --prompt=raw --steps=20 --model=flux3

clip = image vs the whole appearance text (cut in pieces of 77 tokens, averaged)
style = image vs the renders of the 8 test heroes, copy = max similarity to the reference renders
"""
import csv
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import torch

HERE = Path(__file__).resolve().parent.parent
STYLE = (", character portrait, upper body, concept art, painterly, dramatic lighting, "
         "dark occult 1920s city in the background")
NEGATIVE = "blurry, low quality, deformed, extra limbs, bad hands, text, watermark, signature, frame"
SHORTEN = ("Rewrite this character description as an image prompt: a comma-separated list of at most 40 words. "
           "Keep only what can be seen (body, face, hair, clothes, colours, weapon, companion). "
           "No names, no story, no sounds.\n\n")
# v2 looks more like the renders, and keeps the gender (v1 drew a man as a woman once)
STYLE_V2 = ", stylized 3D hero render, bold silhouette, angular shard background, rim lighting"
NEGATIVE_V2 = NEGATIVE + ", photo, realistic, oil painting, sketch, watercolor"
SHORTEN_V2 = ("Rewrite this character description as an image prompt: a comma-separated list of at most 40 words. "
              "Start with gender, age and build. Then keep only what can be seen (face, hair, clothes, colours, "
              "weapon, companion). No names, no story, no sounds.\n\n")
TEST_HEROES = ["Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"]
N_REFS = 4  # renders given to ip-adapter


def load_heroes(run):
    rows = [json.loads(line) for line in open(HERE / "results" / "runs" / f"{run}.jsonl", encoding="utf-8")]
    return [r for r in rows if r["seed"] == 0 and r.get("hero") and r["hero"].get("appearance")]


def load_renders(test, fill="white"):
    # test=True -> the 8 test heroes, else the others
    from PIL import Image
    out = []
    for f in sorted((HERE / "data" / "deadlock" / "renders").glob("*.png")):
        if (f.stem in TEST_HEROES) == test:
            im = Image.open(f).convert("RGBA")
            im = im.crop(im.getchannel("A").getbbox())
            s = min(im.size)
            l, t = (im.width - s) // 2, (im.height - s) // 2
            im = im.crop((l, t, l + s, t + s))
            color = (255, 255, 255, 255)
            if fill == "mean":
                from PIL import ImageStat
                color = (tuple(int(c) for c in ImageStat.Stat(im.convert("RGB"), mask=im.getchannel("A")).mean)
                         + (255,))
            bg = Image.new("RGBA", im.size, color)
            out.append(Image.alpha_composite(bg, im).convert("RGB"))
    return out


def shorten_all(rows, path, instruction=SHORTEN):
    # qwen makes the appearance shorter, saved to a json
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HERE / "models" / "qwen3_4b")
    model = AutoModelForCausalLM.from_pretrained(HERE / "models" / "qwen3_4b", dtype=torch.bfloat16).to("cuda")
    out = {}
    for r in rows:
        msgs = [{"role": "user", "content": instruction + r["hero"]["appearance"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)["input_ids"].to("cuda")
        gen = model.generate(ids, max_new_tokens=100, do_sample=False)
        text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
        out[str(r["request"])] = re.sub(r"\s+", " ", text).strip(" .")
        print("short:", out[str(r["request"])])
    del model
    gc.collect(); torch.cuda.empty_cache()
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def pieces(text, tok, limit=75):
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        cand = (cur + " " + s).strip()
        if cur and len(tok(cand)["input_ids"]) > limit:
            out.append(cur); cur = s
        else:
            cur = cand
    return out + [cur] if cur else out


def main_flux(run, opts):
    import flux_portrait as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows, style = load_heroes(run), opts.get("flux_style", "bright")
    lora = None if opts.get("lora") == "none" else "step2000"
    scale = float(opts.get("lora_scale", 1.0))
    outdir = HERE / "results" / "portraits" / (f"{run}_flux3_16_{style}" + (f"_lora{scale:g}" if lora else ""))
    outdir.mkdir(parents=True, exist_ok=True)
    cap_file = HERE / "results" / "portraits" / f"{run}_flux3_captions_{style}.json"
    caps = json.loads(cap_file.read_text(encoding="utf-8")) if cap_file.exists() else {}
    if len(caps) < len(rows):
        tok = AutoTokenizer.from_pretrained(HERE / "models" / "qwen3_4b")
        llm = AutoModelForCausalLM.from_pretrained(HERE / "models" / "qwen3_4b", dtype=torch.bfloat16).to("cuda")
        for r in rows:
            caps.setdefault(str(r["request"]), F.caption(tok, llm, r["hero"]["appearance"], style))
        del llm; gc.collect(); torch.cuda.empty_cache()
        cap_file.write_text(json.dumps(caps, indent=1, ensure_ascii=False), encoding="utf-8")
    gen_file = outdir / "gen.json"
    if gen_file.exists():
        times, tokens, cut, peak = json.loads(gen_file.read_text())
    else:
        torch.cuda.reset_peak_memory_stats()
        drawn = F.draw_many([caps[str(r["request"])] for r in rows], 16, [r["seed"] for r in rows], lora, scale)
        for r, (img, _) in zip(rows, drawn):
            img.save(outdir / f"{r['request']:02d}.png")
        times = [sec for _, sec in drawn]
        tokens, cut = [len(caps[str(r["request"])].split()) for r in rows], 0
        peak = torch.cuda.max_memory_allocated() / 2**30
        gen_file.write_text(json.dumps([times, tokens, cut, peak]))
    label = f"flux3+{style}" + (f"+lora{scale:g}" if lora else "")
    score_run(run, "flux_caption", 16, label, scale if lora else 0.0, rows, outdir, times, tokens, cut, peak)


def main():
    run = sys.argv[1]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--") and "=" in a)
    if opts.get("model") == "flux3":
        return main_flux(run, opts)
    mode, steps, style = opts.get("prompt", "llm"), int(opts.get("steps", 30)), opts.get("style", "none")
    scale = float(opts.get("scale", 1.0 if style == "instant" else 0.3)) if style != "none" else 0.0
    #lora from train_lora.py
    lora_name = opts.get("lora", "step2000")
    lora = (lora_name, float(opts.get("lora_scale", 0.85))) if lora_name != "none" else None
    if lora and not (HERE / "loras" / "sdxl" / lora[0]).exists():
        sys.exit(f"loras/sdxl/{lora[0]} not found: train it with train_lora.py (captions, cache, train) "
                 "or pass --lora=none")
    look = opts.get("look", "v2")
    anatomy, fix_hands = opts.get("neg", "anatomy") == "anatomy", opts.get("hands") == "fix"
    rows = load_heroes(run)
    name = f"{run}_{mode}_{steps}" + (f"_{style}{scale:g}" if style != "none" else "")
    if lora:
        name += f"_lora{lora[0].replace('step', '')}x{lora[1]:g}"
    if look == "v2":
        name += "_v2"
    name += ("_neg" if anatomy else "") + ("_handfix" if fix_hands else "")
    outdir = HERE / "results" / "portraits" / name
    outdir.mkdir(parents=True, exist_ok=True)
    short = {}
    if mode == "llm":
        short = shorten_all(rows, HERE / "results" / "portraits" / f"{run}_short{'_v2' if look == 'v2' else ''}.json",
                            SHORTEN_V2 if look == "v2" else SHORTEN)

    gen_file = outdir / "gen.json"  # so we don't redraw everything if scoring crashes
    if gen_file.exists():
        times, tokens, cut, peak = json.loads(gen_file.read_text())
    else:
        times, tokens, cut, peak = generate(rows, mode, short, steps, outdir, style, scale, lora, look, anatomy,
                                            fix_hands)
        gen_file.write_text(json.dumps([times, tokens, cut, peak]))
    label = (style if not lora
             else f"lora{lora[0].replace('step', '')}x{lora[1]:g}" + (f"+{style}" if style != "none" else ""))
    label += ("+v2" if look == "v2" else "") + ("+neg" if anatomy else "") + ("+handfix" if fix_hands else "")
    score_run(run, mode, steps, label, scale, rows, outdir, times, tokens, cut, peak)


def detect_hands(detector, img, conf=0.2):
    r = detector(img, conf=conf, verbose=False)[0]
    return [tuple(int(v) for v in b) + (round(float(c), 2),)
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]


def fix_hands(inpaint, detector, img, prompt, negative, seed, steps):
    # like adetailer: crop around the hand, upscale to 1024, inpaint, paste back
    from PIL import Image, ImageDraw, ImageFilter
    hands = detect_hands(detector, img)
    for k, (x0, y0, x1, y1, _) in enumerate(hands):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = int(min(max(256, 2 * max(x1 - x0, y1 - y0)), min(img.size)))
        l = int(min(max(0, cx - s / 2), img.width - s)); t = int(min(max(0, cy - s / 2), img.height - s))
        crop = img.crop((l, t, l + s, t + s)).resize((1024, 1024), Image.LANCZOS)
        f = 1024 / s
        mask = Image.new("L", (1024, 1024), 0)
        pad = 0.15 * max(x1 - x0, y1 - y0)
        ImageDraw.Draw(mask).rectangle([(x0 - pad - l) * f, (y0 - pad - t) * f, (x1 + pad - l) * f,
                                        (y1 + pad - t) * f], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(24))
        out = inpaint(prompt=prompt, negative_prompt=negative, image=crop, mask_image=mask, strength=0.45,
                      num_inference_steps=steps, guidance_scale=7.0,
                      generator=torch.Generator("cuda").manual_seed(seed * 100 + k)).images[0]
        img.paste(out.resize((s, s), Image.LANCZOS), (l, t), mask.resize((s, s)))
    return img, hands


def generate(rows, mode, short, steps, outdir, style, scale, lora=None, look="v1", anatomy=False, hands=False):
    style_line, negative = (STYLE_V2, NEGATIVE_V2) if look == "v2" else (STYLE, NEGATIVE)
    if anatomy:
        negative += (", extra hands, extra arms, extra fingers, missing fingers, fused fingers, mutated hands, "
                     "malformed limbs")
    from diffusers import StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained(HERE / "models" / "sdxl", torch_dtype=torch.float16,
                                                     variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    trigger = ""
    if lora:
        pipe.load_lora_weights(str(HERE / "loras" / "sdxl" / lora[0]), adapter_name="style")
        pipe.set_adapters(["style"], adapter_weights=[lora[1]])
        trigger = "dlkstyle, "  # same as in train_lora.py
    refs = []
    if style != "none":
        pipe.load_ip_adapter(str(HERE / "models" / "ipadapter"), subfolder="sdxl_models",
                             weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
                             image_encoder_folder="models/image_encoder")
        pipe.to("cuda")
        # instant = only the style block
        pipe.set_ip_adapter_scale(scale if style == "ipa" else {"up": {"block_0": [0.0, scale, 0.0]}})
        refs = load_renders(test=False, fill="mean" if look == "v2" else "white")
    if hands:
        (outdir / "raw").mkdir(exist_ok=True)
    hand_log, raws = {}, []
    times, tokens, cut = [], [], 0
    torch.cuda.reset_peak_memory_stats()
    for i, r in enumerate(rows):
        body = short[str(r["request"])] if mode == "llm" else r["hero"]["appearance"]
        prompt = trigger + body + style_line
        n = len(pipe.tokenizer(prompt)["input_ids"])
        tokens.append(n); cut += n > 77
        extra = {"ip_adapter_image": [random.Random(i).sample(refs, N_REFS)]} if refs else {}
        t = time.time()
        img = pipe(prompt, negative_prompt=negative, num_inference_steps=steps, guidance_scale=7.0,
                   generator=torch.Generator("cuda").manual_seed(i), **extra).images[0]
        torch.cuda.synchronize()
        times.append(time.time() - t)
        img.save(outdir / ("raw" if hands else ".") / f"{r['request']:02d}.png")
        raws.append((i, r, body, img))
        print(f"{r['request']:2d} {r['hero']['name'][:28]:28} {times[-1]:5.1f}s {n} tokens", flush=True)
    if hands:
        #second pass, it hangs if the detector is loaded before
        from diffusers import StableDiffusionXLInpaintPipeline
        from ultralytics import YOLO
        detector = YOLO(str(HERE / "models" / "detectors" / "hand_yolov8n.pt"))
        #not from_pipe, that one goes to fp32
        inpaint = StableDiffusionXLInpaintPipeline(**pipe.components)
        inpaint.set_progress_bar_config(disable=True)
        for (i, r, body, img), k in zip(raws, range(len(times))):
            t = time.time()
            hand_prompt = trigger + "detailed hand with five fingers, " + body + style_line
            img, found = fix_hands(inpaint, detector, img, hand_prompt, negative, i, steps)
            hand_log[r["request"]] = {"before": found, "after": detect_hands(detector, img)}
            torch.cuda.synchronize()
            dt = time.time() - t
            times[k] += dt
            img.save(outdir / f"{r['request']:02d}.png")
            print(f"{r['request']:2d} hands: {len(found)} fixed in {dt:5.1f}s", flush=True)
        (outdir / "hands.json").write_text(json.dumps(hand_log, indent=1))
    peak = torch.cuda.max_memory_allocated() / 2**30
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    return times, tokens, cut, peak


def score_run(run, mode, steps, style, scale, rows, outdir, times, tokens, cut, peak):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained(HERE / "models" / "clip").to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(HERE / "models" / "clip")

    def feats(out):  # transformers 5 gives an object, 4 a tensor
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def image_emb(images):
        e = feats(clip.get_image_features(**proc(images=images, return_tensors="pt").to("cuda")))
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def score(img_emb, text):
        t = proc(text=pieces(text, proc.tokenizer), return_tensors="pt", padding=True, truncation=True).to("cuda")
        e = feats(clip.get_text_features(**t))
        e = e / e.norm(dim=-1, keepdim=True)
        return float((e @ img_emb).mean() * 100)

    test_emb, ref_emb = image_emb(load_renders(test=True)), image_emb(load_renders(test=False))
    real_style = float((ref_emb @ test_emb.T).mean() * 100)
    match, mismatch, styl, copy = [], [], [], []
    for i, r in enumerate(rows):
        emb = image_emb([Image.open(outdir / f"{r['request']:02d}.png")])[0]
        match.append(score(emb, r["hero"]["appearance"]))
        mismatch.append(score(emb, rows[(i + 1) % len(rows)]["hero"]["appearance"]))
        styl.append(float((test_emb @ emb).mean() * 100))
        copy.append(float((ref_emb @ emb).max() * 100))

    mean = lambda xs: sum(xs) / len(xs)
    warm = times[1:] if len(times) > 1 else times  # first one is warmup
    summary = {"run": run, "prompt": mode, "steps": steps, "style": style, "scale": scale, "images": len(rows),
               "clip": round(mean(match), 2), "clip_mismatch": round(mean(mismatch), 2),
               "better_than_mismatch": f"{sum(m > x for m, x in zip(match, mismatch))}/{len(rows)}",
               "style_score": round(mean(styl), 2), "style_real_art": round(real_style, 2),
               "copy_max": round(mean(copy), 2),
               "s_per_image": round(mean(warm), 1), "peak_gb": round(peak, 1) if peak else None,
               "prompt_tokens": round(mean(tokens), 1), "prompts_cut": f"{cut}/{len(rows)}"}
    print("PORTRAITS", summary)
    new = not (HERE / "results" / "portraits.csv").exists()
    with open(HERE / "results" / "portraits.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time"] + list(summary))
        w.writerow([time.strftime("%Y-%m-%d %H:%M")] + list(summary.values()))


if __name__ == "__main__":
    main()
