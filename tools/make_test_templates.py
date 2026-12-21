# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""Writes two test-picture workflow templates for the owner (ComfyUI's normal 'Save' format, ComfyUI's own nodes only):
one for checkpoint models (SDXL, Illustrious, NoobAI, Pony, SD 1.5) and one for diffusion models with their own text
encoder and VAE (Z-Image, Anima, Qwen-Image …). Open in ComfyUI, pick the files, set the numbers, Save, then read it in
LoRA Studio › Settings › Test pictures. Run: python tools/make_test_templates.py [out folder]"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "templates"

# input name, type for each node's settings (in ComfyUI's order); widget markers make them readable without ComfyUI
WIDGETS = {
    "CheckpointLoaderSimple": [("ckpt_name", "COMBO")],
    "UNETLoader": [("unet_name", "COMBO"), ("weight_dtype", "COMBO")],
    "CLIPLoader": [("clip_name", "COMBO"), ("type", "COMBO"), ("device", "COMBO")],
    "VAELoader": [("vae_name", "COMBO")],
    "ModelSamplingDiscrete": [("sampling", "COMBO"), ("zsnr", "BOOLEAN")],
    "ModelSamplingAuraFlow": [("shift", "FLOAT")],
    "CLIPSetLastLayer": [("stop_at_clip_layer", "INT")],
    "LoraLoader": [("lora_name", "COMBO"), ("strength_model", "FLOAT"), ("strength_clip", "FLOAT")],
    "CLIPTextEncode": [("text", "STRING")],
    "EmptyLatentImage": [("width", "INT"), ("height", "INT"), ("batch_size", "INT")],
    "EmptySD3LatentImage": [("width", "INT"), ("height", "INT"), ("batch_size", "INT")],
    "KSampler": [("seed", "INT"), ("steps", "INT"), ("cfg", "FLOAT"), ("sampler_name", "COMBO"),
                 ("scheduler", "COMBO"), ("denoise", "FLOAT")],
    "VAEDecode": [],
    "SaveImage": [("filename_prefix", "STRING")],
    "MarkdownNote": [],
}
LINKED = {  # inputs that take a link
    "ModelSamplingDiscrete": [("model", "MODEL")], "ModelSamplingAuraFlow": [("model", "MODEL")],
    "CLIPSetLastLayer": [("clip", "CLIP")], "LoraLoader": [("model", "MODEL"), ("clip", "CLIP")],
    "CLIPTextEncode": [("clip", "CLIP")],
    "KSampler": [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                 ("latent_image", "LATENT")],
    "VAEDecode": [("samples", "LATENT"), ("vae", "VAE")], "SaveImage": [("images", "IMAGE")],
}
OUTPUTS = {
    "CheckpointLoaderSimple": [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
    "UNETLoader": [("MODEL", "MODEL")], "CLIPLoader": [("CLIP", "CLIP")], "VAELoader": [("VAE", "VAE")],
    "ModelSamplingDiscrete": [("MODEL", "MODEL")], "ModelSamplingAuraFlow": [("MODEL", "MODEL")],
    "CLIPSetLastLayer": [("CLIP", "CLIP")], "LoraLoader": [("MODEL", "MODEL"), ("CLIP", "CLIP")],
    "CLIPTextEncode": [("CONDITIONING", "CONDITIONING")], "EmptyLatentImage": [("LATENT", "LATENT")],
    "EmptySD3LatentImage": [("LATENT", "LATENT")], "KSampler": [("LATENT", "LATENT")], "VAEDecode": [("IMAGE", "IMAGE")],
    "SaveImage": [], "MarkdownNote": [],
}
OFF = 4   # bypassed: ComfyUI passes the input straight through; Ctrl+B turns the node on


class WF:
    def __init__(self):
        self.nodes, self.links = [], []

    def node(self, i, typ, pos, values, title="", mode=0, size=(340, 110), color=None):
        ins = [{"name": n, "type": t, "link": None} for n, t in LINKED.get(typ, [])]
        ins += [{"name": n, "type": t, "widget": {"name": n}, "link": None} for n, t in WIDGETS[typ]]
        widgets = list(values)
        if typ == "KSampler":                       # seed, then ComfyUI's "control after generate"
            widgets = [values[0], "fixed"] + list(values[1:])
        n = {"id": i, "type": typ, "pos": list(pos), "size": list(size), "flags": {}, "order": i, "mode": mode,
             "inputs": ins,
             "outputs": [{"name": nm, "type": t, "links": [], "slot_index": k} for k, (nm, t) in enumerate(OUTPUTS[typ])],
             "properties": {"Node name for S&R": typ}, "widgets_values": widgets}
        if title:
            n["title"] = title
        if color:
            n["color"], n["bgcolor"] = color
        self.nodes.append(n)

    def link(self, a, aslot, b, bname):
        lid = len(self.links) + 1
        na = next(n for n in self.nodes if n["id"] == a)
        nb = next(n for n in self.nodes if n["id"] == b)
        t = na["outputs"][aslot]["type"]
        na["outputs"][aslot]["links"].append(lid)
        slot = next(k for k, x in enumerate(nb["inputs"]) if x["name"] == bname)
        nb["inputs"][slot]["link"] = lid
        self.links.append([lid, a, aslot, b, slot, t])

    def save(self, path: Path):
        d = {"last_node_id": max(n["id"] for n in self.nodes), "last_link_id": len(self.links), "nodes": self.nodes,
             "links": self.links, "groups": [], "config": {}, "extra": {"ds": {"scale": 0.8, "offset": [40, 40]}},
             "version": 0.4}
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")


EDIT = ("#353020", "#4a4128")      # amber-ish: the nodes to set
EXTRA = ("#223333", "#2f4747")     # teal-ish: turn on only for some models

NOTE_CKPT = """## LoRA Studio test template: checkpoint models

**For:** SDXL, Illustrious, NoobAI-XL (EPS and V-pred), Pony, SD 1.5. One saved copy per model family.

**What LoRA Studio takes from it:** the model, the sampler, scheduler, steps, CFG, the size, the negative prompt,
CLIP skip, V-pred, and the *first paragraph* of the positive prompt (quality words such as `masterpiece, best quality`
or `score_9, …`, put in front of every test prompt). It makes its own prompts from your captions and puts the LoRA in
itself, at strength 1.0.

**Set (amber nodes):**
1. *Load Checkpoint*: the model you trained on.
2. *Positive*: only the quality words in the first paragraph (or nothing). The second paragraph is for your own tries.
3. *Negative*, *Size* and *KSampler*: as you like them for this model.

**Turn on only when needed (teal nodes, select + Ctrl+B):**
- *V-prediction*: NoobAI-XL V-pred only.
- *CLIP skip*: Pony (-2) or an SD 1.5 anime model (-2). Not for Illustrious or NoobAI.
- *LoRA (your own tries)*: to try a LoRA by hand in ComfyUI. LoRA Studio ignores this node.

**Good starting points:**

| Family | Sampler / scheduler | Steps | CFG | Size |
|---|---|---|---|---|
| SDXL / photo | dpmpp_2m / karras | 28 | 6-7 | 832×1216 |
| Illustrious | euler_ancestral / normal | 28 | 5-6 | 832×1216 |
| NoobAI EPS | euler_ancestral / normal | 28 | 5-5.5 | 832×1216 |
| NoobAI V-pred | euler / normal | 28 | 4-5 | 832×1216 |
| Pony | euler_ancestral / normal | 25 | 7 | 832×1216 |
| SD 1.5 | dpmpp_2m / karras | 25 | 7 | 512×768 |

**Then:** Workflow › Save (or Export), and in LoRA Studio: Settings › Test pictures › the family › *Your workflow*.
Check the line it shows: the model and numbers must be yours."""

NOTE_UNET = """## LoRA Studio test template: diffusion models

**For:** models loaded as three files: the model, a text encoder and a VAE (Z-Image, Anima, Qwen-Image …).
One saved copy per model family. Z-Image Turbo and MOSS-Image also have LoRA Studio's own workflow (a button on their
card in Settings › Test pictures), made from ComfyUI's example settings: use this template only if you want other
settings.

**What LoRA Studio takes from it:** the three files and their loader settings, the CLIP type, the shift, the sampler,
scheduler, steps, CFG, the size and the negative prompt. It makes its own prompts from your captions and puts the LoRA
in itself (Z-Image Turbo at strength 1.3, the rest at 1.0).

**Set (amber nodes):**
1. *Load Diffusion Model*: the model you trained on (Z-Image Base LoRAs: the Turbo model).
2. *Load CLIP*: the text encoder **and the type** that your own working workflow for this model uses.
3. *Load VAE*: the VAE of that model.
4. *Shift*, *Size*, *KSampler* and the prompts: as in your own working workflow.

**Example values (already filled in): Z-Image Turbo**: Qwen3 4B, type `lumina2`, `ae.safetensors`, shift 3,
res_multistep / simple, 8 steps, CFG 1, 832×1216, no negative.

**For another model:** copy the files, the CLIP type, the shift (delete the *Shift* node if your workflow has none)
and the sampler numbers from the workflow you already use for that model in ComfyUI.

**Turn on only when needed (teal, select + Ctrl+B):** *LoRA (your own tries)*: to try a LoRA by hand in ComfyUI.
LoRA Studio ignores this node.

**Then:** Workflow › Save (or Export), and in LoRA Studio: Settings › Test pictures › the family › *Your workflow*.
Check the line it shows: the files and numbers must be yours."""


def checkpoint():
    w = WF()
    w.node(1, "CheckpointLoaderSimple", (40, 80), ["Illustrious-XL-v0.1.safetensors"], "Load Checkpoint (your model)",
           size=(380, 100), color=EDIT)
    w.node(2, "ModelSamplingDiscrete", (40, 230), ["v_prediction", True], "V-prediction (NoobAI V-pred only)",
           mode=OFF, color=EXTRA)
    w.node(3, "CLIPSetLastLayer", (40, 360), [-2], "CLIP skip (Pony / SD 1.5 anime only)", mode=OFF, color=EXTRA)
    w.node(4, "LoraLoader", (40, 480), ["", 1.0, 1.0], "LoRA (your own tries; LoRA Studio ignores it)", mode=OFF,
           size=(380, 130), color=EXTRA)
    w.node(5, "CLIPTextEncode", (470, 40), ["masterpiece, best quality\n\n1girl, solo, upper body, looking at viewer"],
           "Positive (1st paragraph: quality words)", size=(420, 180), color=EDIT)
    w.node(6, "CLIPTextEncode", (470, 260), ["worst quality, low quality, lowres, bad anatomy, bad hands, watermark"],
           "Negative", size=(420, 150), color=EDIT)
    w.node(7, "EmptyLatentImage", (470, 450), [832, 1216, 1], "Size", size=(300, 110), color=EDIT)
    w.node(8, "KSampler", (930, 40), [42, 28, 6.0, "euler_ancestral", "normal", 1.0], "KSampler", size=(320, 270),
           color=EDIT)
    w.node(9, "VAEDecode", (930, 350), [], size=(200, 50))
    w.node(10, "SaveImage", (1290, 40), ["lorastudio_test"], size=(420, 460))
    w.node(11, "MarkdownNote", (1750, 40), [NOTE_CKPT], "How to use this template", size=(620, 760))
    w.link(1, 0, 2, "model")
    w.link(2, 0, 4, "model")
    w.link(1, 1, 3, "clip")
    w.link(3, 0, 4, "clip")
    w.link(4, 0, 8, "model")
    w.link(4, 1, 5, "clip")
    w.link(4, 1, 6, "clip")
    w.link(5, 0, 8, "positive")
    w.link(6, 0, 8, "negative")
    w.link(7, 0, 8, "latent_image")
    w.link(8, 0, 9, "samples")
    w.link(1, 2, 9, "vae")
    w.link(9, 0, 10, "images")
    return w


def diffusion():
    w = WF()
    w.node(1, "UNETLoader", (40, 60), ["z_image_turbo_bf16.safetensors", "default"], "Load Diffusion Model (your model)",
           size=(380, 110), color=EDIT)
    w.node(2, "CLIPLoader", (40, 210), ["qwen_3_4b.safetensors", "lumina2", "default"],
           "Load CLIP (text encoder + type)", size=(380, 130), color=EDIT)
    w.node(3, "VAELoader", (40, 380), ["ae.safetensors"], "Load VAE", size=(380, 80), color=EDIT)
    w.node(4, "ModelSamplingAuraFlow", (40, 500), [3.0], "Shift", size=(300, 80), color=EDIT)
    w.node(5, "LoraLoader", (40, 620), ["", 1.0, 1.0], "LoRA (your own tries; LoRA Studio ignores it)", mode=OFF,
           size=(380, 130), color=EXTRA)
    w.node(6, "CLIPTextEncode", (470, 40), ["a photo of a person standing in a park"], "Positive (your own tries)",
           size=(420, 160), color=EDIT)
    w.node(7, "CLIPTextEncode", (470, 240), [""], "Negative", size=(420, 130), color=EDIT)
    w.node(8, "EmptySD3LatentImage", (470, 410), [832, 1216, 1], "Size", size=(300, 110), color=EDIT)
    w.node(9, "KSampler", (930, 40), [42, 8, 1.0, "res_multistep", "simple", 1.0], "KSampler", size=(320, 270),
           color=EDIT)
    w.node(10, "VAEDecode", (930, 350), [], size=(200, 50))
    w.node(11, "SaveImage", (1290, 40), ["lorastudio_test"], size=(420, 460))
    w.node(12, "MarkdownNote", (1750, 40), [NOTE_UNET], "How to use this template", size=(620, 720))
    w.link(1, 0, 4, "model")
    w.link(4, 0, 5, "model")
    w.link(2, 0, 5, "clip")
    w.link(5, 0, 9, "model")
    w.link(5, 1, 6, "clip")
    w.link(5, 1, 7, "clip")
    w.link(6, 0, 9, "positive")
    w.link(7, 0, 9, "negative")
    w.link(8, 0, 9, "latent_image")
    w.link(9, 0, 10, "samples")
    w.link(3, 0, 10, "vae")
    w.link(10, 0, 11, "images")
    return w


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint().save(OUT / "LoRA Studio test - checkpoint models.json")
    diffusion().save(OUT / "LoRA Studio test - diffusion models.json")
    print(f"Written to {OUT}")
