# Deadlock hero generator

MSGAI26 course project (Université de Neuchâtel), by Tanguy Godat, Tim Gouvernon and Keenan Hardy.

A small local model (Qwen3-4B-Instruct, no fine-tuning) writes **new playable heroes** for the game Deadlock. They have to
fit the game's lore (real factions, places and events) while being new: not a copy of the 44 existing heroes, and not a
copy of each other. It runs on one 16 GB GPU, and SDXL with a style LoRA draws a portrait of each hero.

How it works: a world sheet of the real factions and places, TF-IDF retrieval of lore sections from the wiki, variety
rules, and a lore checker that keeps the best of 3 answers and sends its problems back as feedback (up to 3 rounds).
The final setup scores **92.7 ± 0.3 / 100** on our 60-hero benchmark in about 60 s per hero.

## Folders

```
src/        all the code (run everything from the project folder: python src/<script>.py)
data_scraping/  Tim's wiki scraper and knowledge graph (run from inside that folder, see below)
data/       the wiki snapshots, per game
  deadlock/   pages.jsonl (wiki), world_sheet.txt, relations_sheet.txt, graph/relations.jsonl
  apex/       pages.jsonl, world_sheet.txt (second game, to show the method is not Deadlock-only)
models/     downloaded model weights (not in the repo, see below)
loras/      our trained LoRAs (not in the repo: trained on Valve's art)
results/    everything the scripts write: runs/, runs.csv, loo.csv, portraits/, creations/ (made by you)
```

| Script | What it does |
|---|---|
| `src/app.py` | Web app: type a request, get a hero sheet and its portrait |
| `src/heroes.py` | The generator (prompt, retrieval, variety rules, checker loop); makes one hero on its own |
| `src/score.py` | The 60-hero benchmark and the lore checker (Format, Consistency, Novelty, Diversity) |
| `src/loo.py` | Leave-one-out test: can it rebuild the 8 hidden heroes from a short description? |
| `src/portraits.py` | SDXL portraits of a run, scored with CLIP |
| `src/make_sheet.py` | Builds `world_sheet.txt` from the wiki (the Deadlock one has hand edits: needs `--force`) |
| `src/graph_sheet.py` | Builds `relations_sheet.txt` from Tim's knowledge graph of the wiki |
| `src/train_lora.py` | Trains the SDXL style LoRA (needs the official hero renders, not included) |
| `src/flux_portrait.py`, `src/train_flux3_lora.py`, `src/portraits_hybrid.py` | FLUX 3 Klein experiments (not the final setup) |
| `data_scraping/scrape_lore.py` | Scrapes a game wiki into a `pages.jsonl` snapshot (`data_scraping/data/<snapshot>/`) |
| `data_scraping/build_graph.py`, `data_scraping/label_relations.py` | Build the knowledge graph from a snapshot and label its relations with qwen3.5:9b (Ollama) |

The generator reads its own copies in `data/<game>/`: `data/deadlock/pages.jsonl` and `data/deadlock/graph/relations.jsonl`
come from Tim's Deadlock snapshot and graph, and `data/apex/pages.jsonl` from his Apex snapshot.

## Setup (Windows, PowerShell)

1. **Python 3.12** and a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. **PyTorch for your GPU first.** NVIDIA: the CUDA build from https://pytorch.org. AMD Radeon on Windows (what we used):
   AMD's ROCm build of PyTorch (we ran torch 2.9.1 + ROCm 7.2.1). Then the rest:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Download the models** into `models/` (about 15 GB for the language model + SDXL + CLIP):
   ```powershell
   hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/qwen3_4b
   hf download stabilityai/stable-diffusion-xl-base-1.0 --local-dir models/sdxl --include "*.json" "*.txt" "*.fp16.safetensors"
   hf download openai/clip-vit-large-patch14 --local-dir models/clip
   ```
   Optional:
   - FLUX 3 Klein (gated: accept the licence on the model page first, non-commercial only):
     `black-forest-labs/flux-3-image-klein` into `models/flux3` and `black-forest-labs/flux-3-image-klein-base` into
     `models/flux3_base`.
   - Hand detector for `portraits.py --hands=fix`: `hand_yolov8n.pt` from `Bingsu/adetailer` into `models/detectors`
     (and `pip install ultralytics`).
4. **Hugging Face token** (only for gated models): create a `.env` file in the project folder with
   `HUGGINGFACE_API_KEY=<your token>`. It is in `.gitignore`: never commit it.

Without our LoRA (not in the repo) the portraits use plain SDXL: they work, but do not look like the game.

## Run it

```powershell
# the app, then open http://127.0.0.1:7860
python src/app.py

# one hero, saved to results/runs/demo.jsonl
python src/heroes.py "a support who heals with blood magic" demo

# the 60-hero benchmark (about 1 hour), one line added to results/runs.csv
python src/score.py my_run

# the same with a setting changed (ablation), e.g. without the world sheet
python src/score.py no_sheet --set=world_sheet=false

# leave-one-out on the 8 hidden heroes, one line added to results/loo.csv
python src/loo.py my_loo

# portraits for a saved run
python src/portraits.py my_run
```

**Another game:** set `GAME=apex` to use the Apex Legends wiki in `data/apex/` instead of Deadlock:
```powershell
$env:GAME = "apex"; python src/app.py
```
Any wiki in the same `pages.jsonl` format works: put it in `data/<game>/` and run `python src/make_sheet.py` once.

## Data and licences

- Deadlock wiki snapshot (`data/deadlock/pages.jsonl`): the Deadlock community wiki, CC BY-SA 4.0.
- Apex Legends wiki snapshot (`data/apex/pages.jsonl`): apexlegends.wiki.gg (8 Dec 2026), under that wiki's licence.
- `data/deadlock/graph/relations.jsonl`: Tim's knowledge graph of the Deadlock wiki (relations extracted and checked with
  qwen3.5:9b through Ollama).
- Valve's official hero renders, our LoRAs trained on them and the generated portraits are **not** included: we used
  them only locally for training and scoring.
