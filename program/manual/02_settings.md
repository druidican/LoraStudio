# First start and settings

## The first start

The very first page is a short **notice**: sd-scripts and musubi-tuner belong to kohya-ss, and LoRA Studio is a GUI
for them. Tick *I have read this and agree* and press *Continue to LoRA Studio*; it is shown only once.

Then the **setup page** asks seven things, one at a time: the trainers, your dataset folder, your model folder,
ComfyUI (the LoRA folder and the picture folder; installs it finds are offered), a Hugging Face token (*Test the
token* checks it), the local LLM (Lemonade: *Install Lemonade and the default model*, or the model you have) and the backup folder. **Every step can be
skipped** and changed later in Settings. Moving from another computer? Open **Import from a backup** at the top and
pick a backup zip: your settings come back and LoRA Studio starts. **Find on this computer** (on the first page)
searches folders you name and fills in the steps with what it finds (see below); you still go through them and press
Finish. *Settings › Health check › Run the setup page again*
shows it again later (or `./start.sh --setup`).

## Settings

**Settings** has its groups in the left menu, grouped like the work: Start, Datasets, Training, Results, Collection and
Care; the search field at the top finds a group by its name. A number next to a group says how many things need a look there. It opens on the **Health check**.

![Settings › Health check: what is set and working, and what needs a look](img/health.jpg)

Each line that needs a look has a link straight to the place where it is fixed. *Check again* reads everything anew.

## Start and network

How LoRA Studio starts: the port, whether the browser opens, the start page. Tick *Reachable on the network* to open
LoRA Studio from another computer or a tablet; it then needs a **login** (a user name and a password), asked for on
the painted logo:

![The login page](img/login.jpg)

*Save and restart* uses it at once; `./start.sh` and the menu shortcut use it from then on (an option typed on the
command line still wins). The same page has **What is installed**: see [Installing](#install).

**Shortcut in the applications menu** (Linux desktops): tick *Show LoRA Studio in the applications menu* and LoRA
Studio appears with its icon in the app grid and search; right-click it in the dock to pin it. Clicking it opens the
page, and when LoRA Studio is not running it starts it first, quietly: no terminal window (the output goes to
`userdata/logs/shortcut-start.log`), and the page opens when it is ready. The **⏻** button at the top right of every
page (and *Shut down LoRA Studio* on this card) shuts the program down; while a training run or the queue is running
it says so and stops the run first, like *Stop now* (the save points written so far stay). Untick to remove the shortcut. When you move the
LoRA Studio folder, the shortcut follows at the next start.


**The phone page** (`/m`): with *Reachable on the network* and a login, open `http://<this computer>:<port>/m` on
your phone on the same Wi-Fi (this card shows the exact address); add it to the home screen to open it like an app.
It shows what is training, a progress bar with the
percentage and the time left, step, epoch, loss and running time;
when a run failed, LoRA Studio's explanation and the last lines of the error; the newest sample picture; the queue.
**Stop now** and **Stop after this run** (while training) and **Start the queue** (when something waits) ask first.
The page is small and asks for about 1 KB every 10 s while training, once a minute otherwise, and not at all while
the phone's screen is off; the picture is fetched only when a new one appears. Light or dark follows the phone.
Pictures and files of the program are only shown to a browser that has logged in.

## Find on this computer

Write the folders to search, one per line (for example `/mnt/Backup` and `~/AI`); only these and their subfolders
(at most 8 deep) are searched, and the list is remembered. **Search** looks for:

- the trainers: sd-scripts (a folder with `sdxl_train_network.py`) and musubi-tuner (`src/musubi_tuner`);
- ComfyUI (`main.py` with `comfy/`): its `output` folder for the pictures, its `models` and `models/loras` folders, and
  LoRA Manager's example pictures folder (from LoRA Manager's own settings);
- your LoRA folder (where LoRA files are, not the `model/` folders of datasets) and the folder that holds your
  datasets (a dataset is a folder with an `<N>_name` repeat folder of pictures);
- every model file: its header is read (once; a second search is quick) to know what it is, and for each LoRA type
  the fitting files are listed per slot, best first. SDXL, Illustrious, Pony and NoobAI files look the same inside,
  so for their base model the file name decides (`Illustrious-XL…` for Illustrious, `NoobAI…` for NoobAI, `…vpred…`
  for V-pred). When the name says nothing, the short label some downloads carry inside (title, prediction type) is
  read instead; a file where neither says it stays unticked (rename it, and search again).

Each suggestion has a tick and a list with the other finds; it is ticked when nothing usable is set now (empty, not
there, or the preset's `/PATH/TO`). **Use the ticked** saves only the ticked ones: a found dataset or LoRA folder is
added in front of the ones you have; model files go to that LoRA type's section, as in Model files. Hidden folders,
venvs, caches, `_reserve`, `_originals` and system folders are skipped.

## Folders

![Settings › Folders](img/set_folders.jpg)

- **sd-scripts folder**: where the trainer is (with its `venv/`).
- **Dataset folders**: one folder per dataset inside them (for example `~/Datasets/pip/`). New datasets are made in
  the first one. Several folders: one per line.
- **LoRA folders**: where ComfyUI reads LoRAs, together with LoRA Manager's files. Finished LoRAs are copied there
  from a dataset's Results, into the folder of their LoRA type.
- **Extra launch script folders** (optional) and the **Model folder** (where the
  model file lists start).
- **ComfyUI picture folder**: where ComfyUI saves pictures, so the LoRA page can show the ones made with a LoRA.

*Save folders and rescan* reads the Collection again with the new folders.

## LoRA types you use

Settings › Trainers and models starts with a tick list of every LoRA type LoRA Studio knows. Untick the ones you never
train and press *Save*: they leave the list in Gather › Setup, the type list and the recommended models in Model
files, the test-picture workflow cards and the health check. A type one of your datasets already uses is marked
*used by a dataset* and stays wherever that dataset needs it, so it keeps training. *Show all* ticks every type again.

## Model files

![Settings › Model files: the base model, VAE and text encoders per LoRA type](img/set_models.jpg)

**Recommended models to train on** (on top): per LoRA type the models worth training on. For photo LoRAs these are
the picks of the photorealism guide on insiderllm.com (SDXL: RealVisXL V5.0, Juggernaut XL Ragnarok, CyberRealistic
XL and SDXL base; SD 1.5: Realistic Vision V6.0 with its VAE; Z-Image Turbo and Base, FLUX.2 klein 4B and Qwen-Image
with their text encoders and VAE); every other type gets its own base model. The types of your datasets come first;
*✓ in use* marks the one a type trains on now.

- **Download and use** fetches every file the type needs (a checkpoint, or a diffusion model with its text encoder(s)
  and VAE) in the background; *Stop the download* stops it, and the next try goes on where it stopped.
- The files are kept in **`_models/`** in your dataset folder (`_models/checkpoints`, `diffusion_models`,
  `text_encoders`, `vae`), so reinstalling LoRA Studio, sd-scripts or ComfyUI never loses them. A **link** to each goes
  into your models folder, where ComfyUI finds it; a file of your own with the same name there is never touched.
  The other model downloads of LoRA Studio (*Download the missing model files*) are kept there the same way.
- The type's model files are set to the download, so new launch scripts train on it.
- Models on **Civitai** (Juggernaut XL, CyberRealistic XL) need your **Civitai API key** (civitai.com › Account
  settings › API keys): paste it and press *Save key*. It is kept in `userdata/civitai_token.txt`, readable only by
  you, and never goes into a backup or a zip.

Pick the files once per LoRA type (Illustrious, SDXL, Anima, …): the base model, VAE and text encoders. New launch
scripts use them. *Refresh file lists* reads the folders again; *training_settings.txt as it is on disk* shows the file itself.

- **Suggestions: which files fit**: every model file is read from its header (model family, text encoder or VAE
  kind, fp16 / fp8); the best match for each slot is marked ★. *Apply suggestions* fills the empty or unsuitable
  slots; nothing is saved until you press *Save*. *Look up online* opens the file's page on Hugging Face or Civitai.
- **A file you don't have yet**: next to a missing file there is **⬇ From Hugging Face**: it downloads the usual file
  for that slot into your models folder and fills the slot. *⬇ Download all missing files* does it for the whole
  type, *Stop download* stops (a download goes on from where it stopped next time). With your Hugging Face token
  (AI helpers, below) gated models work too, once you have accepted their licence on huggingface.co. For another
  file, open *Download any file from Hugging Face* and paste the file's link.
- **LoRA subtypes** (for example Pony): a subtype trains exactly like its base type but has its own model files and
  file tag (`pipPONYV1`). *Add subtype*, then pick it as LoRA type above and choose its files.

> **Don't** pick a model of another family (an SD 1.5 checkpoint for SDXL, a VAE as the checkpoint): the run fails
> with "The model does not fit this LoRA type".

> **Don't** pick ComfyUI's small int8 / fp8 / GGUF files (`…_int8_convrot`, `…_fp8_mixed`, `.gguf`) for training:
> they are for making pictures (MOSS-Image is the exception: sd-scripts trains on its `…_int8_convrot` files). musubi-tuner types (Z-Image, Qwen-Image, FLUX.2) stop at stage 1 *Check files* with
> the file's name; use the full bf16 file (musubi makes it smaller in memory itself with fp8). Z-Image
> needs plain Qwen3 4B as its text encoder (`qwen_3_4b.safetensors`), not Qwen3-VL. A VAE with a similar name can
> be another VAE: Anima and Qwen-Image train with `qwen_image_vae.safetensors`, Z-Image with the FLUX `ae.safetensors`.
> MOSS-Image trains with `qwen3.5_9b_int8_convrot.safetensors`, not the W4A8 GPTQ text encoder ComfyUI uses: a run with
> that one is stopped before it starts.

## Trainers and GPU

![Settings › Trainers and GPU](img/set_trainers.jpg)

The sd-scripts and musubi-tuner folders and their venv, and the GPU (*Detect GPU*; AMD: the gfx version). If you
installed with `install.sh` and chose *use my own trainers*, these point at your folders and venv.

- **Picture tools**: quality rating, look-alikes, crops around the person, watermark removal and gentle upscaling.
  They run in the sd-scripts venv on your GPU, never during a training run, and stop after 5 idle minutes. *Install
  the picture tools* adds what is missing.
- **Advanced: low-level trainer and GPU values**: environment values for the trainers (*Save environment*), and
  *Update all launch scripts* writes changed values into the scripts you already have.

## AI helpers

![Settings › AI helpers: the LLM models, which one is the default, start and stop](img/set_ai.jpg)

**Claude: why a run went NaN** (top card): when LoRA Studio stops a run because the loss went NaN, Claude (Anthropic's
AI, on the internet) reads its troubleshooting zip (launch script, NaN steps, log, packages; never your pictures) and
says why, with the settings to change (see [Training](#training)). The switch turns it off; on Linux paste the Claude
API key here (the same key file RPGAssistant uses). Each look costs a little on the key.

**The local LLM** reads pictures and writes captions. It is **Lemonade**, and RPGAssistant uses the same one: one
install, one set of models, one place for its settings (they are shared by both programs).

- **Which AI is used depends only on the operating system.** On **Linux** it is the local LLM (Lemonade), everything
  below. On **macOS and Windows** it is **Claude** (Anthropic's AI, on the internet) with this computer's own API key:
  paste it (console.anthropic.com) and press *Save key*; questions and pictures go to Anthropic and each costs a
  little. The key is shared with RPGAssistant on the same computer; the Lemonade parts are hidden. Using another
  computer's LLM over the network is no longer possible.
- **Off until needed.** Nothing runs at boot. The first step that asks a question starts it (the first answer takes a
  little longer), and it **stops by itself** when nothing has used it for the minutes you set (*Stop when unused for*;
  0 = only when closing), or when the last of the two programs closes. Starting a training run stops it to free video
  memory; it starts again the next time a step needs it.
- **Install Lemonade** (shown when it is missing) installs it from the Lemonade PPA, asking for your password, turns
  off its own start at boot and downloads the two default models (*Qwen2.5-VL 7B abliterated*, the default, and *Qwen2.5-VL 7B Instruct*, about 6 GB each). A default model
  that is missing is also downloaded by itself the first time it is needed.
- **Start now / Stop now** start or stop it by hand. *Stop Lemonade starting at boot* appears only when the system
  service of the package is still switched on. *Lemonade's own page* opens its web page (models, logs) while it runs.
- **GPU backend** (Vulkan is the fastest on RX 9000 cards in the 2026 tests; ROCm also works) and **context size**
  apply the next time it starts. A bigger context uses more video memory.
- The **default model** (the menu, or the round button in the table) is used for captions, the sort and the picture
  checks; only models that can read pictures can be the default. **Load** puts one in video memory ahead of time,
  **Unload** frees it.
- *Get another model* downloads one by Lemonade name, or a GGUF model from Hugging Face as `org/Model-GGUF:Q4_K_M`,
  or removes one. *Download the default models* fetches the defaults again.
- *Models you already have* lists old Ollama models that have a known replacement, and uses a folder of `.gguf` files
  you already have where it is (nothing is copied).
- *Log* shows the end of the LLM's log, for when something does not start.
- **The app menu** has *Lemonade (local LLM)* (put there by the install, or the first time LoRA Studio or
  RPGAssistant starts): it starts the LLM when it is off and opens Lemonade's own page in an app window (Brave,
  Chromium or Chrome; else your browser). It still stops by itself when unused, also when no program runs. Right-click
  the icon for *Stop the local LLM*.

The top bar always shows the LLM's state: **● LLM: model** (in video memory), **○ LLM: on, no model**, **○ LLM: off**
(starts when needed) or **– LLM missing**.

**Hugging Face token**: for gated models and the downloads above (a *Read* token is enough). It is kept readable only
by you and masked in the run log. It is never written into a launch script (they sit in your dataset folders, which may be synced): LoRA Studio passes it when it runs a script, and a script run in a terminal reads it from the token file. Scripts from before 1.221126 that held it are cleaned when the program starts.

## Test pictures (ComfyUI)

![Settings › Test pictures](img/set_comfy.jpg)

The ComfyUI address (*Test* checks it) and your LoRA folder as ComfyUI sees it. Import your own ComfyUI workflow per
model family once (Workflow › Save, Export or Export (API) in ComfyUI): SDXL, Illustrious, Pony, NoobAI-XL EPS, NoobAI-XL V-pred, Anima,
Qwen-Image, Chroma, Z-Image and MOSS-Image each have their own (a GGUF loader in your workflow is kept). LoRA Studio takes only the settings from it (the model
files, sampler, scheduler, steps, CFG, size, negative prompt, CLIP skip, V-pred, shift and the quality words of the
first paragraph of the positive prompt); it makes its own prompts from your captions and puts the LoRA in itself. Check
the line it shows after reading: the model and numbers must be yours. A workflow saved by an older ComfyUI is read with
ComfyUI's help, so ComfyUI must be running then; a workflow without a model loader is refused. Z-Image Turbo LoRAs are tested at strength 1.3: trained with the training adapter, which is not in the
finished file, they come through weaker at 1.0 (the LoRA page's *How to use it* says so too). A family without a workflow of its own uses LoRA Studio's. **Use LoRA Studio's workflow** sets it up again (for
example after you imported one that did not work out); the model files are found by name in any folder ComfyUI
knows, and a missing one is named:

| Family | Model | In front of every test prompt | Sampler, CFG, steps, size |
|---|---|---|---|
| SDXL | Juggernaut XL Ragnarok | – (a photo negative prompt) | DPM++ 2M SDE Karras, 6, 30, CLIP skip 2, 960×1280 |
| Illustrious | Illustrious-XL v0.1 | masterpiece, best quality and more quality words | Euler a, 3, 30, CLIP skip 2, 768×1024 |
| Pony | Realism by Stable Yogi (Pony V6.5) | quality and score_ words | Euler a, 6, 30, CLIP skip 2, 768×1024 |
| NoobAI-XL EPS | NoobAI-XL 1.1 | masterpiece, best quality, newest, absurdres, highres, safe | Euler a, 5.5, 28, 832×1216 |
| NoobAI-XL V-pred | NoobAI-XL V-pred 1.0 | as EPS | Euler, 5, 28, v-prediction with zero terminal SNR |
| Anima | Anima base 1.0, Qwen3 0.6B, the Qwen-Image VAE | quality and score words | DPM++ 2M SDE / simple, 4, 50, 768×1024 |
| Qwen-Image | Qwen-Image 2512 int8 + the Lightning 4-step LoRA, Qwen2.5-VL 7B, the Qwen-Image VAE | – | Euler / simple, 1, 4, shift 3.1, 768×1024 |
| Chroma | gonzalomo Chroma v3.0 (GGUF Q4_K_M), T5-XXL (GGUF Q4_K_M), the FLUX AE; needs the ComfyUI-GGUF nodes | – (CFG 1 ignores the negative) | Euler / beta, 1, 10, shift 1, 768×1024 |
| Z-Image Turbo | the files your ComfyUI has (int8 / fp8 first) | – (CFG 1 ignores the negative) | res_multistep, simple, 1, 8 steps, shift 3 |
| MOSS-Image | the SFT model (int8 first), any Qwen3.5 9B text encoder, the FLUX.2 VAE | – | er_sde, simple, 2.5, 25 steps, 1024×1024, block 22 skipped in the negative half for the first half of the steps (ComfyUI's own MOSS workflow) |

Reading your own workflow also understands a few common helper nodes: number and sampler literals, *easy positive* /
*easy negative*, ComfyUI's *Switch* (the branch that is switched on), *Resolution Pixaroma* (its size), the GGUF loaders, *T5 Tokenizer Options*, the custom sampler
(*SamplerCustomAdvanced* with its CFG guider, sampler select and scheduler nodes), and a speed
LoRA (Lightning, Hyper, LCM, DMD …) in front of the sampler, which is kept in the test pictures because the steps and
CFG only work with it. Other LoRAs in your workflow are left out: LoRA Studio adds the LoRA it tests itself.

When you rename a model file or move it to another subfolder of ComfyUI after reading the workflow, LoRA Studio finds it again (same name in another folder, or the same name written differently, like `novaFurryAM_v30` and `NovaFurryAMV30`) and remembers ComfyUI's new name. When the file is really gone, the test pictures stop with its name: pick the model again in ComfyUI, save the workflow and read it again here.

The NoobAI files are in `program/Training/workflows/` to open in ComfyUI. A V-pred LoRA's test pictures always use
v-prediction, also with a workflow of your own. LoRA Studio then makes test pictures with every save point of a run,
with the same model, sampler and size as your workflow: how many prompts, and whether they are made by themselves.
When they are, they are made **right after each run, before the next one in the queue starts**: for the save point
to try first and the final file. Then ComfyUI is told to unload its models, so the next training gets the whole GPU,
and the LoRA card gets the first test picture as its preview. ComfyUI must be running during the queue; when it is
not, the pictures are made as soon as it answers.

**Upscale workflow** (dataset pictures): your own ComfyUI workflow for the Detailed scan's upscales, sharpening and
detail crops, for example **SeedVR2** (with a GGUF model if your video memory needs it). Save it in ComfyUI (*Workflow ›
Save*, or *Export (API)*) and drop the file here. It runs as it is; LoRA Studio only puts each picture into its *Load
Image* node and takes the result from its *Save Image* node. In a *SeedVR2 Video Upscaler* node it also sets:

- the **size**: the short side the LoRA type trains at, and a cap for the long side;
- the **noise** (*Automatic*): none for sharpening at the same size; input noise 0.1 up to 0.4 the more a picture grows
  (it hides the blocks and smearing of small sources); a little latent noise above 3×, which can soften detail.
  *The workflow's own values* leaves them as you set them.

Before an upscale, LoRA Studio unloads the LLM models, so the two don't share the video memory.

**Inpaint workflow** (removing watermarks): your own ComfyUI inpaint workflow for Prepare › Watermarks and size's *Remove* and *Paint over
it yourself*, for example an SDXL / Illustrious one (Load Image → Grow Mask → Inpaint Model Conditioning → KSampler →
VAE Decode → Image Composite Masked → Save Image). It needs one *Load Image* node whose MASK output says what to fill
in. LoRA Studio cuts a window of about 1024 px around each mark, sends it with the mark as the mask (the transparent
part), gives the KSampler a new seed and pastes back only the filled-in part, so the rest of the picture stays as it
was. Marks close together share one window. While ComfyUI is not running, the picture tools fill in instead.
*Stop using it* goes back to the picture tools.

## Look and base models

How the Collection looks and how it tells which base model a LoRA was trained on:

- **Base models**: `Name = keywords`, checked top to bottom against a LoRA's own data (for example
  `Illustrious = illustrious, nova`).
- **NSFW previews**: blur them (hover to show), from which level, and also when the level is unknown.
- **Colour the Collection cards by purpose**: a border and a label in the colour of the purpose (character, art
  style, object, worn item, action / pose, concept). Pick the colours and press *Save colours*; *Default colours* goes back; off
  keeps every card white.

## Backup, Updates and Version

See [Updates, backups and the machine check](#care).
