"""Hybrid: FLUX 3 + LoRA draws the hero (correct anatomy), then SDXL + our Deadlock LoRA repaints it (image-to-image)
with the report's final SDXL prompt (LoRA 0.85, look v2, anatomy negatives). 20 report heroes, scored like the others.
    python src/portraits_hybrid.py 0.4,0.5,0.6     (needs portraits.py final_s1 --model=flux3 first; history step 25)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
sys.path.insert(0, "D:/Ai Project")
import torch
from PIL import Image
import portraits as P
from diffusers import StableDiffusionXLImg2ImgPipeline

AI = Path(__file__).resolve().parent.parent   # the project folder
SRC = AI / "results" / "portraits" / "final_s1_flux3_16_bright_lora1"
STRENGTHS = [float(x) for x in sys.argv[1].split(",")]
ANATOMY = ", extra hands, extra arms, extra fingers, missing fingers, fused fingers, mutated hands, malformed limbs"

rows = P.load_heroes("final_s1")
short = json.loads((AI / "results" / "portraits" / "final_s1_short_v2.json").read_text(encoding="utf-8"))
pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(AI / "models" / "sdxl", torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.load_lora_weights(str(AI / "loras" / "sdxl" / "step2000"), adapter_name="style")
pipe.set_adapters(["style"], adapter_weights=[0.85])
negative = P.NEGATIVE_V2 + ANATOMY
done = {}
for st in STRENGTHS:
    out = AI / "results" / "portraits" / f"final_s1_hybrid_flux_sdxl{st:g}"
    out.mkdir(parents=True, exist_ok=True)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for r in rows:
        i = r["request"]
        prompt = "dlkstyle, " + short[str(i)] + P.STYLE_V2
        init = Image.open(SRC / f"{i:02d}.png").convert("RGB")
        t = time.time()
        img = pipe(prompt, image=init, strength=st, negative_prompt=negative, num_inference_steps=30, guidance_scale=7.0,
                   generator=torch.Generator("cuda").manual_seed(0)).images[0]
        torch.cuda.synchronize()
        times.append(time.time() - t)
        img.save(out / f"{i:02d}.png")
    done[st] = (out, times, torch.cuda.max_memory_allocated() / 2**30)
    print(f"strength {st:g}: {sum(times[1:]) / (len(times) - 1):.1f} s per repaint", flush=True)
del pipe; torch.cuda.empty_cache()
for st, (out, times, peak) in done.items():
    P.score_run("final_s1", "hybrid", 30, f"flux3lora+sdxl_lora0.85_img2img{st:g}", st, rows, out, times, [0] * len(rows), 0, peak)
