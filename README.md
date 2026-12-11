# Deadlock hero generator

MSGAI26 project (Université de Neuchâtel) - Tanguy Godat, Tim Gouvernon, Keenan Hardy

We use Qwen3-4B-Instruct (no fine-tuning) to make new heroes for Deadlock that fit the lore of the game but are not
copies of the existing heroes. The model gets a world sheet (list of the real factions and places), wiki sections found
with TF-IDF, and some rules against repeats. A checker looks at the answers and sends the problems back (best of 3,
max 3 tries). SDXL with a LoRA we trained makes the portraits. Everything runs on one 16 GB GPU.

Final setup: 92.7 +- 0.3 on our benchmark (60 heroes), about 60 s per hero. More details in the report.

## Folders

- `src/` our code, run it from the project folder (`python src/<script>.py`)
- `data_scraping/` Tim's wiki scraper and knowledge graph scripts
- `data/deadlock/`, `data/apex/` wiki snapshots (pages.jsonl) and the sheets
- `models/` the downloaded models (not in the repo)
- `loras/` our LoRAs (not in the repo, they are trained on Valve's art)
- `results/` what the scripts write (runs, csv files, portraits)

Scripts:
- `app.py` the gradio app
- `heroes.py` the generator
- `score.py` the benchmark
- `loo.py` leave-one-out test on the 8 hidden heroes
- `portraits.py` SDXL portraits + CLIP scores
- `make_sheet.py`, `graph_sheet.py` make the world sheet and the relations sheet
- `train_lora.py` trains the SDXL LoRA (you need the hero renders for this)
- `flux_portrait.py`, `train_flux3_lora.py`, `portraits_hybrid.py` FLUX 3 tests, not used in the final setup
- `data_scraping/scrape_lore.py`, `build_graph.py`, `label_relations.py` scraping and the graph (uses qwen3.5:9b with Ollama)

## Setup

We used Windows with an AMD GPU (torch 2.9.1 + ROCm 7.2.1). With NVIDIA install the normal CUDA torch from
pytorch.org first.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Models (about 15 GB):

```powershell
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/qwen3_4b
hf download stabilityai/stable-diffusion-xl-base-1.0 --local-dir models/sdxl --include "*.json" "*.txt" "*.fp16.safetensors"
hf download openai/clip-vit-large-patch14 --local-dir models/clip
```

Optional: FLUX 3 Klein (gated, accept the licence first) `black-forest-labs/flux-3-image-klein` in `models/flux3` and
`black-forest-labs/flux-3-image-klein-base` in `models/flux3_base`. For `--hands=fix` you need `hand_yolov8n.pt` from
`Bingsu/adetailer` in `models/detectors` and `pip install ultralytics`.

For gated models put your token in a `.env` file: `HUGGINGFACE_API_KEY=...` (don't commit it).

Without our LoRA the portraits are plain SDXL, they work but don't look like the game.

## Running

```powershell
python src/app.py                                    # then open http://127.0.0.1:7860
python src/heroes.py "a support who heals with blood magic" demo
python src/score.py my_run                           # 60 heroes, ~1 hour
python src/score.py no_sheet --set=world_sheet=false
python src/loo.py my_loo
python src/portraits.py my_run
```

For Apex Legends instead of Deadlock: `$env:GAME = "apex"` before running. Other wikis work too if they are in the same
pages.jsonl format (put it in `data/<game>/` and run `python src/make_sheet.py`).

## Data

- Deadlock wiki snapshot: Deadlock community wiki, CC BY-SA 4.0
- Apex wiki snapshot: apexlegends.wiki.gg (8 Dec 2026)
- `data/deadlock/graph/relations.jsonl`: Tim's graph of the Deadlock wiki
- The official renders, our LoRAs and the generated portraits are not in the repo, we only used them locally.
