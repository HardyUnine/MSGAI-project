"""gradio app to make a hero + portrait
python src/app.py   (then go to http://127.0.0.1:7860)
saves hero.json, hero.md, portrait.png and settings.json in <output folder>/<hero name>/
"""
import gc
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import heroes as gen  # has to be before torch
import portraits as P
import flux_portrait as F
import torch
import gradio as gr

HERE = Path(__file__).resolve().parent.parent
DEFAULTS = dict(gen.SETTINGS)
USED = []  #heroes made in this session
HAS_LORA = (HERE / "loras" / "sdxl" / "step2000").exists()
HAS_RENDERS = ((HERE / "data" / "deadlock" / "renders").exists()
               and any((HERE / "data" / "deadlock" / "renders").glob("*.png")))
HAS_FLUX = F.AVAILABLE
HAS_FLUX_LORA = (F.LORA_DIR / "step2000").exists()


def free_qwen():
    if gen.model is not None:
        gen.model = None
        gc.collect(); torch.cuda.empty_cache()


def shorten(appearance):
    msgs = [{"role": "user", "content": P.SHORTEN_V2 + appearance}]
    ids = gen.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)["input_ids"].to("cuda")
    out = gen.model.generate(ids, max_new_tokens=100, do_sample=False)
    return re.sub(r"\s+", " ", gen.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)).strip(" .")


def as_markdown(hero, request):
    abilities = "\n".join(f"{i}. **{a.get('name', '?')}**: {a.get('description', '')}"
                          for i, a in enumerate(hero.get("abilities") or [], 1) if isinstance(a, dict))
    return (f"# {hero.get('name', '?')}\n\n"
            f"**Faction:** {hero.get('faction', '?')}  \n**Role:** {hero.get('role', '?')}  \n*Request: {request}*\n\n"
            f"## Appearance\n{hero.get('appearance', '')}\n\n## Background\n{hero.get('background', '')}\n\n"
            f"## Personality\n{hero.get('personality', '')}\n\n## Abilities\n{abilities}\n")


def safe_name(text):
    return re.sub(r"[^\w\- ]", "", str(text)).strip().replace(" ", "_")[:60] or "hero"


def create(request, out_folder, seed, world_sheet, avoid_repeats, max_tries, parallel, temperature, k,
           make_portrait, portrait_prompt, lora_on, lora_scale, look, anatomy, steps, style, style_scale,
           model, flux_steps, flux_lora, flux_style, progress=gr.Progress()):
    request = (request or "").strip()
    if not request:
        raise gr.Error("Describe the hero you want first.")
    out_root = Path(out_folder or (HERE / "results" / "creations")).expanduser()

    # hero
    gen.SETTINGS.update(DEFAULTS)
    gen.SETTINGS.update(world_sheet=world_sheet, avoid_repeats=avoid_repeats, max_tries=int(max_tries),
                        parallel=int(parallel), temperature=float(temperature), k=int(k))
    progress(0.05, desc="Loading the language model" if gen.model is None else "Writing the hero")
    gen.load()
    progress(0.15, desc="Writing the hero (retrieval, best-of-n, checker)")
    t = time.time()
    hero, raw, sources = gen.make_hero(request, int(seed), USED if avoid_repeats else [])
    hero_s = time.time() - t
    if not isinstance(hero, dict) or not hero.get("name"):
        raise gr.Error("The model did not return a valid hero. Try another seed. Raw answer:\n" + raw[:500])
    USED.append((str(hero["name"]), str(hero.get("faction") or "")))

    folder = out_root / safe_name(hero["name"])
    if folder.exists():  # don't overwrite
        folder = out_root / f"{safe_name(hero['name'])}_{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True, exist_ok=True)
    md = as_markdown(hero, request)
    (folder / "hero.json").write_text(json.dumps(hero, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "hero.md").write_text(md, encoding="utf-8")
    info = {"request": request, "seed": int(seed), "hero_seconds": round(hero_s, 1), "tries": gen.LAST_TRIES,
            "hero_settings": {k_: v for k_, v in gen.SETTINGS.items() if k_ != "banned_names"}, "sources": sources}

    #portrait with flux
    image = None
    if make_portrait and model == "flux3":
        progress(0.55, desc="Writing the full scene caption for FLUX 3")
        text = F.caption(gen.tok, gen.model, hero["appearance"], flux_style)
        free_qwen()
        progress(0.6, desc="Drawing the portrait (loads FLUX 3, ~1-2 min)")
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        F.draw(text, int(flux_steps), int(seed), "step2000", float(flux_lora)).save(folder / "portrait.png")
        image = str(folder / "portrait.png")
        info["portrait"] = {"model": "FLUX 3 Image Klein (distilled)", "caption": text, "steps": int(flux_steps),
                            "lora": (["loras/flux3/step2000", float(flux_lora)]
                                     if HAS_FLUX_LORA and flux_lora > 0 else None),
                            "style": flux_style, "seed": int(seed), "seconds": round(time.time() - t, 1),
                            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    # portrait with sdxl
    elif make_portrait:
        short = {}
        if portrait_prompt == "llm":
            progress(0.55, desc="Shortening the appearance into an image prompt")
            short = {"0": shorten(hero["appearance"])}
        free_qwen()
        progress(0.6, desc="Drawing the portrait (loads SDXL)")
        lora = ("step2000", float(lora_scale)) if lora_on else None
        style_kind = style if HAS_RENDERS else "none"
        with tempfile.TemporaryDirectory() as tmp:
            times, _, _, peak = P.generate([{"request": 0, "seed": 0, "hero": hero}], portrait_prompt, short,
                                           int(steps), Path(tmp), style_kind, float(style_scale), lora, look, anatomy)
            shutil.copy(Path(tmp) / "00.png", folder / "portrait.png")
        image = str(folder / "portrait.png")
        info["portrait"] = {"model": "SDXL", "prompt": portrait_prompt, "short_prompt": short.get("0"),
                            "steps": int(steps),
                            "lora": list(lora) if lora else None, "look": look, "anatomy_negatives": anatomy,
                            "style": style_kind, "style_scale": float(style_scale) if style_kind != "none" else None,
                            "seconds": round(times[0], 1), "peak_gb": round(peak, 1)}
        gc.collect(); torch.cuda.empty_cache()
    (folder / "settings.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    status = (f"Saved to **{folder}**  \nHero: {hero_s:.0f} s, {gen.LAST_TRIES} tries"
              + (f"  ·  Portrait: {info['portrait']['seconds']:.0f} s" if image else ""))
    progress(1.0, desc="Done")
    return md, image, status


with gr.Blocks(title=f"{gen.GAME_TITLE} hero creator") as demo:
    gr.Markdown(f"# {gen.GAME_TITLE} hero creator\nDescribe a hero, choose the options, and the hero sheet and "
                "portrait are "
                "saved in the output folder. Defaults = the final setup of our report.")
    with gr.Row():
        with gr.Column(scale=1):
            request = gr.Textbox(label="Hero request", lines=3,
                                 placeholder="e.g. a stealthy assassin who uses shadows and smoke")
            out_folder = gr.Textbox(label="Output folder", value=str(HERE / "results" / "creations"))
            with gr.Accordion("Hero options (Qwen3-4B)", open=False):
                seed = gr.Number(label="Seed (same seed + same options = same hero)", value=0, precision=0)
                world_sheet = gr.Checkbox(label="World sheet (list of real factions and places)", value=True)
                avoid_repeats = gr.Checkbox(label="Avoid repeats (tell the model the heroes made in this session)",
                                            value=True)
                max_tries = gr.Slider(1, 5, value=DEFAULTS["max_tries"], step=1,
                                      label="Max tries (the checker sends a broken hero back with feedback)")
                parallel = gr.Slider(1, 5, value=DEFAULTS["parallel"], step=1,
                                     label="Answers per try (best-of-n, in one batch)")
                temperature = gr.Slider(0.1, 1.5, value=DEFAULTS["temperature"], step=0.05, label="Temperature")
                k = gr.Slider(0, 12, value=DEFAULTS["k"], step=1, label="Wiki sections retrieved (TF-IDF)")
            make_portrait = gr.Checkbox(label="Draw a portrait", value=True)
            model = gr.Radio([("SDXL + Deadlock LoRA (most like the game)", "sdxl"),
                              ("FLUX 3 Klein + LoRA (better hands, less like the game)", "flux3")],
                             value="sdxl", interactive=HAS_FLUX,
                             label="Portrait model"
                                   + ("" if HAS_FLUX else " (models/flux3 or models/flux3_base missing)"))
            with gr.Accordion("Portrait options (FLUX 3)", open=False):
                flux_steps = gr.Slider(8, 32, value=16, step=1, label="Steps (the distilled model is made for 16)")
                flux_lora = gr.Slider(0.0, 1.2, value=1.0 if HAS_FLUX_LORA else 0.0, step=0.05,
                                      interactive=HAS_FLUX_LORA, label="Deadlock LoRA strength" + (
                                          "" if HAS_FLUX_LORA else " (not trained: run train_flux3_lora.py)"))
                flux_style = gr.Radio(["bright", "dark"], value="bright",
                                      label="Style line: bright = saturated colours (best), dark = moody palette")
            with gr.Accordion("Portrait options (SDXL)", open=False):
                portrait_prompt = gr.Radio(["llm", "raw"], value="llm",
                                           label="Prompt: llm = Qwen shortens the appearance, raw = the text as it is")
                lora_on = gr.Checkbox(label="Deadlock style LoRA" + ("" if HAS_LORA else " (not trained: run "
                                      "train_lora.py)"), value=HAS_LORA, interactive=HAS_LORA)
                lora_scale = gr.Slider(0.0, 1.2, value=0.85, step=0.05, label="LoRA strength")
                look = gr.Radio(["v2", "v1"], value="v2",
                                label="Look: v2 = 3D render prompt (default), v1 = painterly concept art")
                anatomy = gr.Checkbox(label="Anatomy negatives (fewer extra hands / fingers)", value=True)
                steps = gr.Slider(10, 50, value=30, step=1, label="Steps")
                style = gr.Radio(["none", "ipa", "instant"], value="none", interactive=HAS_RENDERS,
                                 label="IP-Adapter with official renders as style references"
                                       + ("" if HAS_RENDERS else " (renders/ missing)"))
                style_scale = gr.Slider(0.0, 1.0, value=0.3, step=0.05, label="IP-Adapter scale")
            with gr.Row():
                max_btn = gr.Button("Max quality (16 GB)")
                default_btn = gr.Button("Report defaults")
            preset_note = gr.Markdown()
            go = gr.Button("Create hero", variant="primary")
            status = gr.Markdown()
        with gr.Column(scale=1):
            portrait = gr.Image(label="Portrait", type="filepath", height=512)
            sheet = gr.Markdown()
    #same order for both buttons
    preset_fields = [world_sheet, avoid_repeats, max_tries, parallel, temperature, k, make_portrait, portrait_prompt,
                     lora_on, lora_scale, look, anatomy, steps, style, style_scale,
                     model, flux_steps, flux_lora, flux_style, preset_note]
    flux_lora_default = 1.0 if HAS_FLUX_LORA else 0.0
    # max = most that fits in 16gb
    MAX = [True, True, 5, 5, 0.8, 6, True, "llm", HAS_LORA, 0.85, "v2", True, 50, "none", 0.3,
           "sdxl", 16, flux_lora_default, "bright",
           "**Max quality**: 5 tries × 5 answers, 50 portrait steps (SDXL + LoRA). Expect about 2–4 min per hero and "
           "~30 s per portrait. In our tests quality levels off around 3 × 3, so this mostly helps hard requests."]
    DEFAULT = [True, True, DEFAULTS["max_tries"], DEFAULTS["parallel"], DEFAULTS["temperature"], DEFAULTS["k"], True,
               "llm", HAS_LORA, 0.85, "v2", True, 30, "none", 0.3, "sdxl", 16, flux_lora_default, "bright",
               "**Report defaults**: the final setup of the report (3 tries × 3 answers, 30 portrait steps)."]
    max_btn.click(lambda: MAX, None, preset_fields)
    default_btn.click(lambda: DEFAULT, None, preset_fields)

    go.click(create,[request, out_folder, seed, world_sheet, avoid_repeats, max_tries, parallel, temperature, k,
                      make_portrait, portrait_prompt, lora_on, lora_scale, look, anatomy, steps, style, style_scale,
                      model, flux_steps, flux_lora, flux_style],
             [sheet, portrait, status])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(inbrowser=True)  # one at a time, one gpu
