"""Hero portraits with FLUX 3 Image Klein (distilled, 16 steps) + our Deadlock LoRA (train_flux3_lora.py, step 2000).

    python src/flux_portrait.py <hero folder> [<hero folder> ...]     redraw the portrait of heroes made with the app

We tried it because SDXL kept breaking anatomy (floating swords, hands not holding anything): FLUX 3 drew 10/10
test heroes with correct hands and weapons. But even with the LoRA it looked less like the game's art than SDXL + its
LoRA (history steps 24-25), so the app keeps SDXL as the default and offers this as an option. Three stages, because the 16 GB GPU cannot hold
everything at once:
  1. caption(): Qwen3-4B (already loaded for the hero) turns the appearance into a full scene caption, with BFL's
     prompt-upsampler system prompt (FLUX 3 is trained on long captions) and our colourful Deadlock style line
  2. Qwen3-VL-4B (FLUX 3's text encoder) turns the caption into embeddings, then leaves the GPU
  3. the 5.6B transformer, with the LoRA merged into its weights before they are stored in fp8 (a LoRA left as
     separate layers on fp8 weights hung), draws the image: ~30 s, 8.7 GB peak
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import torch

HERE = Path(__file__).resolve().parent.parent   # the project folder (the scripts live in src/)
MODEL = HERE / "models" / "flux3"                       # distilled transformer + VAE
TEXT_ENCODER = HERE / "models" / "flux3_base" / "text_encoder"
LORA_DIR = HERE / "loras" / "flux3"
AVAILABLE = (MODEL / "transformer").exists() and TEXT_ENCODER.exists()
TRIGGER = "dlkstyle painted key art from the video game Deadlock. "      # as in the LoRA captions
STYLES = {
    # bright: best of our FLUX tries, though still less game-like than SDXL + LoRA (the dark one made every hero black)
    "bright": ("Style: official character art of the video game Deadlock by Valve: stylized hand-painted 3D hero "
               "render, slightly exaggerated proportions, bold readable silhouette, painterly textures, warm rim "
               "lighting, rich saturated colours with clear contrast between the costume colours, the face well lit, "
               "a bright two-tone background of large angular painted shard shapes. One character, framed from the "
               "knees up, in a confident dynamic pose; hands and weapons drawn exactly as described."),
    "dark": ("Style: official character art of the video game Deadlock by Valve: stylized hand-painted 3D hero render, "
             "slightly exaggerated proportions, bold readable silhouette, painterly textures, dramatic rim lighting, "
             "dark moody 1920s occult city palette, angular painted shard shapes in the background. One character, "
             "framed from the knees up, in a confident dynamic pose; hands and weapons drawn exactly as described."),
}


def free():
    gc.collect(); torch.cuda.empty_cache()


def caption(tok, model, appearance, style="bright"):
    """Stage 1: the full scene caption, written by an already loaded Qwen3-4B-Instruct (tokenizer, model)."""
    system = json.loads((HERE / "models" / "flux3_base" / "pup_system_prompts.json").read_text(encoding="utf-8"))["t2i"]
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": "A character portrait of a new hero (do not write any name in the caption).\n"
                                        f"{appearance}\n{STYLES[style]}"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
    out = model.generate(ids.to(model.device), max_new_tokens=700, do_sample=False, repetition_penalty=1.05)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def draw_many(texts, steps=16, seed=0, lora="step2000", scale=1.0, size=1024):
    """Stages 2 and 3: captions -> [(PIL image, seconds)], loading each model once. The GPU is empty afterwards.
    seed: one int for all images, or one per caption."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from diffusers import ModularPipeline
    from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
    use_lora = bool(lora) and scale > 0 and (LORA_DIR / lora).exists()
    seeds = seed if isinstance(seed, (list, tuple)) else [seed] * len(texts)
    proc = AutoProcessor.from_pretrained(TEXT_ENCODER)
    te = Qwen3VLForConditionalGeneration.from_pretrained(TEXT_ENCODER, dtype=torch.bfloat16).to("cuda")
    embeds = [Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(te, proc, (TRIGGER if use_lora else "") + t,
                                                               device="cuda").cpu() for t in texts]
    del te; free()

    blocks = ModularPipeline.from_pretrained(MODEL).blocks
    for b in ("prompt_upsampler", "text_encoder"):
        if b in blocks.sub_blocks:
            blocks.sub_blocks.pop(b)
    pipe = blocks.init_pipeline(MODEL)
    pipe.load_components(names=["transformer", "vae"], dtype={"vae": torch.float32, "default": torch.bfloat16})
    if use_lora:                      # merge into the bf16 weights first, then store them in fp8
        pipe.load_lora_weights(LORA_DIR / lora, adapter_name="dlk")
        pipe.fuse_lora(lora_scale=scale)
        pipe.unload_lora_weights()
    pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    pipe.transformer.to("cuda"); pipe.vae.to("cuda")
    out = []
    for e, sd in zip(embeds, seeds):
        t = time.time()
        img = pipe(prompt_embeds=e.to("cuda"), num_inference_steps=steps, height=size, width=size,
                   generator=torch.Generator().manual_seed(int(sd)), output="images")[0]
        torch.cuda.synchronize()
        out.append((img, time.time() - t))
    del pipe, embeds; free()
    return out


def draw(text, steps=16, seed=0, lora="step2000", scale=1.0, size=1024):
    return draw_many([text], steps, seed, lora, scale, size)[0][0]


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    folders = [Path(a) for a in sys.argv[1:]]
    tok = AutoTokenizer.from_pretrained(HERE / "models" / "qwen3_4b")
    llm = AutoModelForCausalLM.from_pretrained(HERE / "models" / "qwen3_4b", dtype=torch.bfloat16).to("cuda")
    caps = {f: caption(tok, llm, json.loads((f / "hero.json").read_text(encoding="utf-8"))["appearance"]) for f in folders}
    del llm; free()
    for f, (img, sec) in zip(caps, draw_many(list(caps.values()))):
        img.save(f / "portrait_flux3.png")
        print(f.name, f"{sec:.0f} s", flush=True)
