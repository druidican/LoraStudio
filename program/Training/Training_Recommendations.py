#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""
Training_Recommendations.py - the tuned settings LoRA Studio uses for new launch scripts.

Lora_Datatypes.py says HOW each LoRA type is trained (trainer, required flags, model files).
This file says WHICH VALUES to use for your goal, and is meant to be replaced as a whole when it is renewed:

  * per model family (SDXL/Illustrious/Pony, SD 1.5, FLUX.1, Chroma, Anima, SD3, Lumina, HunyuanImage, Z-Image Turbo)
  * per purpose   : character, style, concept/object
  * per priority  : balanced, quality (best quality), fast (fastest)
  * scaled by the number of images, with checks for image size and the model files chosen

How the step target is found (per family + purpose, see RECS):
    steps = views_per_image x number_of_images, kept between steps_min and steps_max
    quality: views, minimum and maximum x 1.25; fast: x 0.7
LoRA Studio's plan (Lora_Datatypes.py) then picks batch, gradient accumulation, repeats and epochs for that target.

Renewing: in LoRA Studio press "Export report for Claude" (Create Data Launch Script tab), send the report together
with this file, and put the returned file in place of this one. It is read fresh every time (no restart needed).
The version and date below are shown in every recommendation, so you can see which one a script came from.

Run it on its own to print the table:  python Training_Recommendations.py
"""

from __future__ import annotations
__version__ = "1.221226o"  # LoRA Studio version, see version.py

import os
import re

VERSION = "1.4"
UPDATED = "2026-12-21"
HARDWARE = "AMD Radeon RX 9070 XT, 16 GB VRAM, ROCm (PyTorch 2.13 + ROCm 10), 32 GB RAM"

SOURCES = [
    "sd-scripts docs: flux_train_network.md (FLUX.1 + Chroma), sd3_train_network.md, lumina_train_network.md, "
    "moss_image_train_network.md, "
    "hunyuan_image_train_network.md, anima_train_network.md, train_network.md (github.com/kohya-ss/sd-scripts)",
    "Chroma1-HD model card (huggingface.co/lodestones/Chroma1-HD): T5-XXL + FLUX AE, T5 padding masked, CFG ~3-4",
    "Anima model card (huggingface.co/circlestone-labs/Anima): train on Anima-Base, keep the LLM adapter frozen, "
    "low LR (2e-5 suggested at rank 32), tags + natural language captions",
    "Illustrious style guide (civarchive.com/articles/25645): ~50 images, ~3000 steps, dim 32, noise offset 0.03-0.05",
    "Illustrious character guide (digitalcreativeai.net): 1024 px, AdamW8bit, cosine, unet 1e-4, ~1600 steps",
    "FLUX.1 style LoRA study (modal.com/blog/fine-tuning-flux-style-lora): styles want a higher rank than characters, "
    "20-25 varied images, best result rank 16 @ 2e-4",
    "Z-Image / musubi-tuner docs (github.com/kohya-ss/musubi-tuner, docs/zimage.md): shift timestep sampling, flow shift 2.0, "
    "network_alpha must be set explicitly (default 1); ostris zimage_turbo_training_adapter_v2 for training on Turbo",
    "Your own tested settings from Lora_Datatypes.py (SDXL 2500 steps, Anima 1e-4 / dim 16 / sigmoid, attn torch)",
]

PURPOSES = {"character": "Character / person", "style": "Art style", "concept": "Concept / object / pose"}
PRIORITIES = {"balanced": "Balanced", "quality": "Best quality", "fast": "Fastest"}

# LoRA type -> family (subtypes such as Pony use their base type)
FAMILY = {"sdxl": "sdxl", "illustrious": "sdxl", "noobai": "sdxl", "noobai_vpred": "sdxl", "sd15": "sd15", "flux": "flux", "chroma": "chroma",
          "anima": "anima", "sd3": "sd3", "lumina": "lumina", "hunyuan": "hunyuan", "zimage": "zimage", "zimagebase": "zimagebase",
          "qwenimage": "qwenimage", "flux2": "flux2", "moss": "moss"}

# ---------------------------------------------------------------------------------------------------------------
# Per family and purpose. views = views per image over the whole run; steps_min/steps_max bound the step target;
# epochs = how many checkpoints to compare; dim/alpha = LoRA rank and alpha; lr = learning rate.
# ---------------------------------------------------------------------------------------------------------------
RECS = {
    "sdxl": {
        "character": dict(views=50, steps_min=1600, steps_max=3000, epochs=12, lr="1e-4", dim=32, alpha=32, noise_offset=0.0357,
                          te_lr="5e-5", tested=dict(batch=1, epochs=16),
                          notes=["Caption with booru tags, trigger word first; drop tags for permanent traits (hair/eye "
                                 "colour, horns) so they bind to the trigger, keep clothes, pose, background, expression.",
                                 "Illustrious and Pony are trained the same way; generate with clip skip 2 as usual for them.",
                                 "Alpha = dim (32/32): with alpha 16 the LoRA learns at half strength, which gave weaker likeness "
                                 "and detail in tests.",
                                 "The owner's tested Illustrious setup: batch 1, AdamW8bit, UNet 1e-4, text encoders trained "
                                 "at 5e-5 (a major difference in his tests), cosine with restarts, min SNR 5, noise offset "
                                 "0.0357, 32/32. Clip skip does nothing in training these LoRAs. "
                                 "No flip: leave --flip_aug out for characters with one-sided features (a side part, a scar)."],
                          # plain SDXL photo models (Juggernaut, RealVis …) when the look is Photo: the Illustrious
                          # recipe overcooks them (owner 2026-12-21: crooked faces, broken limbs, a warped picture;
                          # the same LoRA looked right at strength 0.6; with UNet only + alpha 16 at 1e-4 still
                          # best at 0.6-0.8, so 5e-5 since 1.221226o)
                          photo=dict(views=35, steps_min=1000, steps_max=1800, alpha=16, te_lr="", lr="5e-5",
                                     notes=["Photo recipe (plain SDXL, look Photo): UNet only, alpha 16 (half of dim), "
                                            "learning rate 5e-5, about 1,400 steps. Photo models are far more sensitive than Illustrious: "
                                            "the anime recipe (text encoders trained, alpha = dim) gave crooked faces "
                                            "and warped pictures that only looked right at strength 0.6.",
                                            "Too weak at strength 1.0? Take a later save point, or raise alpha to 24."])),
        "style": dict(views=30, steps_min=2000, steps_max=4000, epochs=10, lr="1e-4", dim=32, alpha=32, noise_offset=0.04,
                      notes=["Style LoRAs need more varied images (30-100+: many subjects, scenes and compositions) and "
                             "a higher rank than characters.",
                             "Caption what is IN each picture (subjects, objects, setting) so the style is what stays "
                             "unexplained and binds to the trigger; do not tag the style itself.",
                             "Noise offset 0.04 by default; 0.05 for heavy, high-contrast styles, 0.03 for light ones."]),
        "concept": dict(views=40, steps_min=1500, steps_max=3000, epochs=12, lr="1e-4", dim=16, alpha=8, noise_offset=0.0357,
                        notes=["Caption everything EXCEPT the concept, and put the trigger word for the concept first; "
                               "show the concept on many different subjects and backgrounds."]),
    },
    "sd15": {
        "character": dict(views=50, steps_min=1200, steps_max=2400, epochs=12, lr="1e-4", dim=32, alpha=16, notes=[]),
        "style": dict(views=30, steps_min=1500, steps_max=3200, epochs=10, lr="1e-4", dim=32, alpha=32,
                      notes=["Caption the content of each image, not the style; 30-100 varied images."]),
        "concept": dict(views=40, steps_min=1200, steps_max=2400, epochs=12, lr="1e-4", dim=16, alpha=8, notes=[]),
    },
    "flux": {
        "character": dict(views=50, steps_min=1600, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32,
                          notes=["Natural-language captions starting with the trigger word work best (T5).",
                                 "Rank 32 / alpha 32 and up to 3000 steps since LoRA Studio 1.091126: rank 16 and about "
                                 "2000 steps gave weak likeness for a person.",
                                 "Still blurry or weak? --fp8_base stores the frozen model in 8 bit, which can cost detail "
                                 "on some AMD cards: take it out and add --blocks_to_swap 18 instead (slower, full precision)."]),
        "style": dict(views=35, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32,
                      notes=["Styles want a higher rank than characters (16 for simple styles, 32+ for detailed ones); "
                             "20-40 varied images; describe the content of each image in sentences."]),
        "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16,
                        notes=["Describe everything except the concept, which the trigger word stands for."]),
    },
    "anima": {
        "character": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16,
                          notes=["Your tested setting (1e-4, dim 16 = alpha). The model's author suggests a lighter touch "
                                 "(about 2e-5 at rank 32): if results look over-baked or stiff, try 5e-5."]),
        "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="5e-5", dim=32, alpha=32,
                      notes=["Anima already knows many styles; a lower LR (5e-5) keeps it from losing its general ability. "
                             "Raise to 1e-4 if the style is too weak at the last epoch."]),
        "concept": dict(views=35, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
    },
    "sd3": {
        "character": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
        "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32, notes=[]),
        "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
    },
    "lumina": {
        "character": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
        "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32, notes=[]),
        "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
    },
    "hunyuan": {
        "character": dict(views=35, steps_min=1100, steps_max=2000, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
        "style": dict(views=30, steps_min=1400, steps_max=2800, epochs=10, lr="1e-4", dim=32, alpha=32, notes=[]),
        "concept": dict(views=35, steps_min=1100, steps_max=2000, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
    },
}
RECS["zimage"] = {
    # Z-Image Turbo through musubi-tuner + the ostris training adapter. 6B model, so a lower LR than the tiny-rank
    # defaults of the SDXL family is not needed; 1e-4 at rank 16 with AdamW is the usual starting point.
    # v1.3 (untested, a first set to try): characters and concepts train at flow shift 3.0, styles at 2.0; save points
    # every 2 epochs get test pictures (Z-Image Turbo workflow), so the best one can be picked.
    "character": dict(views=50, steps_min=1600, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32, shift=3.0,
                      notes=["Z-Image Turbo needs the training adapter (--base_weights); the finished LoRA is used WITHOUT it.",
                             "Discrete flow shift 3.0 (2.0 before v1.3): a higher shift spends more of the training on the "
                             "large shapes, where a face, its proportions and the build are learned; 2.0 favours fine "
                             "texture. Blurry fine detail at the best save point? Try 2.0 (More settings).",
                             "Turbo is a distilled model, so LoRAs trained on it have a ceiling. For the best likeness, train "
                             "on Z-Image Base (its own LoRA type) and use the LoRA on Turbo.",
                             "Captions: short natural sentences starting with the trigger word (Qwen3 reads them); leave out "
                             "the face, hair colour, freckles and tattoos so the trigger word learns them.",
                             "Raised in v1.1 from rank 16 / 1200-2200 steps / 768 px: that gave weak likeness for a real person."]),
    "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32, shift=2.0,
                  notes=["Styles want more rank than characters; describe what is IN each picture, not the style.",
                         "Flow shift 2.0: a style lives in texture and brush work, the fine detail."]),
    "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, shift=3.0,
                    notes=["Flow shift 3.0: a concept is mostly shape and layout."]),
}
RECS["zimagebase"] = {
    # Z-Image Base through musubi-tuner (docs/zimage.md: shift 2.0, LR 1e-4, rank 32), no training adapter.
    "character": dict(views=50, steps_min=1600, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32,
                      notes=["Z-Image Base trains without the adapter, so the LoRA learns the undistilled model: better "
                             "likeness than Turbo, and it also works on Turbo.",
                             "Weak likeness at the last epoch? Try Discrete flow shift 3.0 (More settings), then rank 64 / "
                             "alpha 64 with 50+ pictures."]),
    "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32, notes=[]),
    "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
}
RECS["qwenimage"] = {
    # Qwen-Image through musubi-tuner (docs/qwen_image.md example: dim 16, LR 5e-5, shift 2.2). 20B: slow, so fewer steps.
    "character": dict(views=35, steps_min=1000, steps_max=2000, epochs=10, lr="5e-5", dim=16, alpha=16,
                      notes=["Documented example values (dim 16, LR 5e-5); musubi says optimal settings are not known yet. "
                             "If likeness is weak at the last epoch, raise the LR to 1e-4 before adding epochs.",
                             "Natural-language captions starting with the trigger word (Qwen2.5-VL reads them)."]),
    "style": dict(views=30, steps_min=1200, steps_max=2500, epochs=10, lr="5e-5", dim=32, alpha=32, notes=[]),
    "concept": dict(views=35, steps_min=1000, steps_max=2000, epochs=10, lr="5e-5", dim=16, alpha=16, notes=[]),
}
RECS["flux2"] = {
    # FLUX.2 klein base through musubi-tuner (docs/flux_2.md example: dim 32, LR 1e-4, flux2_shift).
    "character": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=32, alpha=32,
                      notes=["Documented example values (dim 32, LR 1e-4); no klein-specific advice exists yet.",
                             "Train on klein-base, not the distilled klein: the distilled one is for inference."]),
    "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32, notes=[]),
    "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=32, alpha=32, notes=[]),
}
RECS["moss"] = {
    # MOSS-Image through sd-scripts (docs/moss_image_train_network.md: rank 16, LR 1e-4 at alpha 1, frozen text encoder).
    # Characters as for the other big DiTs here (FLUX, Chroma, Z-Image): rank 32 = alpha, 1e-4; rank 16 gave weak
    # likeness on those. Untested on MOSS: save points every 2 epochs get test pictures, so the best one can be picked.
    "character": dict(views=45, steps_min=1400, steps_max=2800, epochs=10, lr="1e-4", dim=32, alpha=32,
                      notes=["First settings for MOSS-Image (not tested on your machine yet): rank 32 = alpha, LR 1e-4, "
                             "the text encoder frozen. Over-baked or stiff at the last save point? Pick an earlier one, or "
                             "retrain at 5e-5. Weak likeness? Retrain at 2e-4 before adding steps.",
                             "Captions: sentences that start with the trigger word, then the class word; leave out what "
                             "never changes about the character so the trigger word learns it.",
                             "Test pictures use the SFT model when ComfyUI has it: a LoRA trained on Base works on SFT."]),
    "style": dict(views=30, steps_min=1500, steps_max=3000, epochs=10, lr="1e-4", dim=32, alpha=32,
                  notes=["Describe what is IN each picture, not the style."]),
    "concept": dict(views=40, steps_min=1200, steps_max=2200, epochs=10, lr="1e-4", dim=16, alpha=16, notes=[]),
}
RECS["chroma"] = RECS["flux"]          # same family, same numbers; Chroma-specific flags live in Lora_Datatypes.py

# Training resolution per family and priority (None = keep the preset's)
RESOLUTION = {
    "sdxl": {"balanced": None, "quality": None, "fast": None},      # SDXL below 1024 loses quality: keep 1024
    "sd15": {"balanced": None, "quality": None, "fast": None},
    "flux": {"balanced": None, "quality": 1024, "fast": 768},
    "chroma": {"balanced": None, "quality": 1024, "fast": 768},
    "anima": {"balanced": None, "quality": 1024, "fast": 768},
    "sd3": {"balanced": None, "quality": 1024, "fast": 768},
    "lumina": {"balanced": None, "quality": 1024, "fast": 768},
    "hunyuan": {"balanced": None, "quality": None, "fast": None},   # trained at 2K only; multi-resolution is discouraged
    "qwenimage": {"balanced": None, "quality": 1328, "fast": 768},   # 1328 is Qwen-Image's native size; musubi: dataset.toml
    "flux2": {"balanced": None, "quality": None, "fast": 768},
    "zimage": {"balanced": None, "quality": None, "fast": 768},     # preset is 1024; musubi: written into dataset.toml
    "zimagebase": {"balanced": None, "quality": None, "fast": 768},
    "moss": {"balanced": None, "quality": None, "fast": 768},
}

# Images smaller than about side x side pixels get upscaled by bucketing (the analysis warns about them)
MIN_SIDE = {"sdxl": 896, "sd15": 448, "flux": 896, "chroma": 896, "anima": 768, "sd3": 896, "lumina": 896,
            "hunyuan": 1536, "zimage": 896, "zimagebase": 896, "qwenimage": 896, "flux2": 896, "moss": 896}
# Caption style the analysis checks for ("natural" = warn when captions are only short tag lists)
CAPTIONS = {"flux": "natural", "chroma": "natural", "sd3": "natural", "lumina": "natural", "hunyuan": "natural",
            "zimage": "natural", "zimagebase": "natural", "qwenimage": "natural", "flux2": "natural", "moss": "natural"}

# Flags to add or remove per family (on top of Lora_Datatypes.py), and why
FLAGS = {
    "lumina": {"add": ['--system_prompt "You are an assistant designed to generate high-quality images based on user prompts."'],
               "why": "Lumina 2 was trained with a system prompt in front of every caption; sd-scripts recommends this one."},
    "hunyuan": {"remove": ["--fp8_base"], "add": ["--fp8_vl", "--model_prediction_type raw"],
                "why": "sd-scripts does not support --fp8_base for HunyuanImage (it uses --fp8_scaled); --fp8_vl keeps "
                       "the 7B text encoder in fp8 while caching, and raw prediction is the recommended default."},
}

PRIORITY_NOTES = {
    "balanced": "Balanced: the usual views per image and resolution for this family.",
    "quality": "Best quality: about 25% more training (views per image), full resolution, more checkpoints to compare. "
               "Takes longer; pick the best epoch rather than the last.",
    "fast": "Fastest: about 30% fewer steps and, where the model allows it, 768 px instead of 1024 (roughly half the time "
            "per step). Good for testing a dataset; train the final LoRA with Balanced or Best quality.",
}


# ---------------------------------------------------------------------------------------------------------------
def family_of(tkey: str, base: str = "") -> str:
    return FAMILY.get(tkey) or FAMILY.get(base or "", "")


def recipe(fam: str, purpose: str, tkey: str = "", label: str = "", look: str = "") -> dict:
    """The numbers for a family and purpose; plain SDXL (not Illustrious, NoobAI or Pony) with the look Photo takes
    the purpose's photo variant where it has one."""
    r = RECS[fam][purpose]
    if look == "photo" and r.get("photo") and not re.search(r"illustrious|noobai|pony", f"{tkey} {label}", re.I):
        return {**{k: v for k, v in r.items() if k != "photo"}, **r["photo"], "is_photo": True}
    return r


def step_target(fam: str, purpose: str, priority: str, n_images: int, r: dict | None = None) -> tuple[int, int, int, int]:
    """(steps, steps_min, steps_max, views) for this many images."""
    r = r or RECS[fam][purpose]
    views, lo, hi = r["views"], r["steps_min"], r["steps_max"]
    f = {"quality": 1.25, "fast": 0.7}.get(priority, 1.0)
    views, lo, hi = round(views * f), round(lo * f), round(hi * f)
    steps = max(lo, min(hi, views * max(1, n_images)))
    return int(round(steps / 50) * 50), lo, hi, views


def _sub(flags: list, pattern: str, repl: str) -> list:
    return [re.sub(pattern, repl, f) for f in flags]


def apply(tkey: str, cfg: dict, purpose: str = "character", priority: str = "balanced", n_images: int = 0,
          model_files: dict | None = None, identify=None, look: str = "") -> tuple[dict, list]:
    """Return (tuned copy of the preset, notes explaining what was changed and why)."""
    fam = family_of(tkey, cfg.get("base", ""))
    if fam not in RECS:
        return dict(cfg), [f"No tuned recommendations for this type yet (Training_Recommendations.py {VERSION})."]
    purpose = purpose if purpose in PURPOSES else "character"
    priority = priority if priority in PRIORITIES else "balanced"
    r = recipe(fam, purpose, tkey, cfg.get("label", ""), look)
    out = dict(cfg)
    flags = list(cfg.get("flags", []))
    notes = [f"**{PURPOSES[purpose]}, {PRIORITIES[priority]}** (Training_Recommendations.py v{VERSION}, {UPDATED})."]

    steps, lo, hi, views = step_target(fam, purpose, priority, n_images, r)
    if r.get("is_photo"):
        notes += r.get("notes", [])[:1]
        # no text encoder training: back to UNet only
        flags = [x for x in flags if not re.match(r"--text_encoder_lr\b", x)]
        if not any(re.search(r"(^|\s)--network_train_unet_only(?=\s|$)", x) for x in flags):
            flags.append("--network_train_unet_only")
    out.update(steps=steps, views=views, targets=(max(lo, round(steps * 0.75)), steps, min(round(hi * 1.1), round(steps * 1.3))))
    epochs = r["epochs"] + (3 if priority == "quality" else -2 if priority == "fast" else 0)
    out["epochs"] = max(6, epochs)
    notes.append(f"Step target {steps} ({views} views per image × {n_images} images, kept within {lo}-{hi} for "
                 f"{PURPOSES[purpose].lower()} LoRAs), over about {out['epochs']} epochs.")

    out["lr"] = r["lr"]
    flags = _sub(flags, r"--network_dim[ =]\S+", f"--network_dim {r['dim']}")
    flags = _sub(flags, r"--network_alpha[ =]\S+", f"--network_alpha {r['alpha']}")
    if priority == "quality" and purpose == "style":
        flags = _sub(flags, r"--network_dim[ =]\S+", f"--network_dim {r['dim'] * 2}")
        notes.append(f"Network dim {r['dim'] * 2}, alpha {r['alpha']}: extra capacity for the detail of a style.")
    else:
        notes.append(f"Network dim {r['dim']}, alpha {r['alpha']}, LR {r['lr']}.")
    # the owner's tested Illustrious script, for Illustrious, NoobAI and Pony (plain SDXL keeps the general numbers)
    tested = r.get("tested") if re.search(r"illustrious|noobai|pony", f"{tkey} {cfg.get('label', '')}", re.I) else None
    if tested:
        out["epochs"] = tested["epochs"]
        notes.append(f"{tested['epochs']} epochs (save points), as in your tested script.")
    if r.get("te_lr"):
        # the text encoders learn too, slowly: an invented trigger word gets a meaning of its own (likeness)
        flags = [re.sub(r"(^|\s)--network_train_unet_only(?=\s|$)", " ", x).strip() for x in flags]
        flags = [x for x in flags if x and not re.match(r"--text_encoder_lr\b", x)] + [f"--text_encoder_lr {r['te_lr']}"]
        out["max_batch"] = min(int(cfg.get("max_batch", 4)), 4)
        notes.append(f"Text encoders trained too, at {r['te_lr']} (half the LR): the trigger word is a new word, and "
                     "training the text encoders lightly lets it stand for this character. It needs more video memory, "
                     f"so the batch size stays at {out['max_batch']} or less. Out of memory or odd colours? Put "
                     "--network_train_unet_only back.")
    if tested:
        out["batch"] = min(int(tested["batch"]), int(out.get("max_batch", tested["batch"])))
        notes.append(f"Batch size {out['batch']}, as in your tested setup.")
    if r.get("shift"):                                  # flow models: where in the noise the training spends its time
        flags = _sub(flags, r"--discrete_flow_shift[ =]\S+", f"--discrete_flow_shift {r['shift']}")
        notes.append(f"Discrete flow shift {r['shift']}.")
    if "noise_offset" in r:
        flags = _sub(flags, r"--noise_offset[ =]\S+", f"--noise_offset {r['noise_offset']}")

    res = RESOLUTION.get(fam, {}).get(priority)
    if res:
        flags = _sub(flags, r"--resolution[ =]\S+", f"--resolution {res},{res}")
        lo_b, hi_b = max(256, res // 2), min(2048, res + res // 2)
        flags = _sub(flags, r"--min_bucket_reso[ =]\S+", f"--min_bucket_reso {lo_b}")
        flags = _sub(flags, r"--max_bucket_reso[ =]\S+", f"--max_bucket_reso {hi_b}")
        notes.append(f"Resolution {res} px (buckets {lo_b}-{hi_b}).")

    fx = FLAGS.get(fam, {})
    for f in fx.get("remove", []):
        flags = [re.sub(rf"(^|\s){re.escape(f)}(?=\s|$)", " ", x).strip() for x in flags]
        flags = [x for x in flags if x]
    for f in fx.get("add", []):
        name = f.split()[0]
        if not any(re.search(rf"(^|\s){re.escape(name)}(?=\s|=|$)", x) for x in flags):
            flags.append(f)
    if fx.get("why"):
        notes.append(fx["why"])
    if fam == "hunyuan" and not any("--blocks_to_swap" in x for x in flags):
        flags.append("--blocks_to_swap 22")
    out["flags"] = flags
    out["min_side"] = MIN_SIDE.get(fam, out.get("min_side"))
    if CAPTIONS.get(fam):
        out["captions"] = CAPTIONS[fam]

    # model files
    mf = {k.lstrip("-"): v for k, v in (model_files or {}).items() if v and "/PATH/TO" not in str(v)}
    if identify:
        base = mf.get("pretrained_model_name_or_path")
        if base and os.path.isfile(os.path.expanduser(base)):
            info = identify(base)
            size_gb = (info.get("size") or 0) / 1024 ** 3
            if fam == "sd3" and size_gb > 10 and not any("--blocks_to_swap" in x for x in flags):
                out["flags"] = flags + ["--blocks_to_swap 24"]
                notes.append(f"The base model is {size_gb:.0f} GB (SD3.5 Large): added --blocks_to_swap 24 to fit 16 GB.")
            if fam == "moss" and not info.get("quant") and size_gb > 6 \
                    and not any(re.search(r"--convrot_int8(\s|$)", x) or "--blocks_to_swap" in x for x in flags):
                out["flags"] = flags = flags + ["--convrot_int8"]
                notes.append(f"The MOSS-Image model is a {size_gb:.0f} GB bf16 file: added --convrot_int8 (made int8 "
                             "while loading) so it fits 16 GB. Your ComfyUI int8_convrot file needs no option.")
            if str(info.get("dtype", "")).startswith("fp8") and not info.get("scaled"):
                notes.append("The base model is already plain fp8: it loads faster, and --fp8_base keeps it as it is.")
        t5 = mf.get("t5xxl")
        if t5 and os.path.isfile(os.path.expanduser(t5)):
            if str(identify(t5).get("dtype", "")).startswith("fp8"):
                notes.append("T5-XXL is fp8: fine, because its outputs are cached once; fp16 is a little more precise.")

    notes.append(PRIORITY_NOTES[priority])
    notes += r.get("notes", [])
    if fam == "anima":
        notes.append("Train on Anima-Base (not Aesthetic or Turbo) and keep the LLM adapter frozen (the default). If your "
                     "sd-scripts has --qwen_image_vae_2d, adding it makes latent caching about 2x faster with less VRAM.")
    if fam in ("flux", "chroma") and priority != "fast":
        notes.append("Speed: if the GPU status shows 3+ GB VRAM free, leave --blocks_to_swap out (it is the slowest part).")
    out["rec_notes"] = notes
    return out, notes


if __name__ == "__main__":
    print(f"Training_Recommendations.py v{VERSION} ({UPDATED}) for {HARDWARE}\n")
    for fam, by in RECS.items():
        for purpose, r in by.items():
            row = [f"{fam:8s} {purpose:10s}"]
            for pr in PRIORITIES:
                s, _, _, v = step_target(fam, purpose, pr, 50)
                row.append(f"{pr}: {s} steps")
            print("  ".join(row), f"| dim {r['dim']}/{r['alpha']} lr {r['lr']}  (for 50 images)")
