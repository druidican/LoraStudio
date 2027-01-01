# LoRA Studio: notes for the next session

Read this first. It says how the project is built, the rules that are not visible in the code, why some things
are the way they are, and what is still open. The owner (L. G. H. Druidican, GitHub `druidican`) does not write
code: the work is done by Claude, the owner tests on real hardware and reports back.

## What it is

A NiceGUI program (Python 3.12; since 1.131126c, before that Gradio, kept on the branch `old`) for training LoRAs
with kohya-ss **sd-scripts** (SD 1.5, SDXL, Illustrious, Pony, Anima, FLUX, SD3, Lumina, Chroma …) and
**musubi-tuner** (Z-Image, Qwen-Image, FLUX.2), mainly on AMD ROCm under Linux, also NVIDIA. It also makes datasets (sort, select, crop, captions), keeps a catalogue of the owner's LoRAs
(the Collection, with LoRA Manager data), runs a training queue and makes test pictures through ComfyUI.

- `lora_studio.py`: entry point (NiceGUI: login, the setup page first when there are no settings, then the page).
  `start.sh` / `install.sh` (Linux, WSL, macOS without trainers),
  `install-windows.ps1` + `Install LoRA Studio.cmd` (installs into WSL2).
- `program/UI/`: the NiceGUI pages (`shell.py` header/tabs/strip/manual, `pg_home.py`, `pg_datasets.py` + `ds_steps.py`
  `ds_train.py` `ds_results.py` `ds_gapfill.py`, `pg_queue.py`, `pg_collection.py` + `lora_page.py`, `pg_settings.py` +
  `set_panels.py`, `setup_page.py`, `login.py`, `widgets.py`, `theme.css`). No logic in them.
- `program/`: `Data/` (datasets, the nine steps: `dsflow.py` meta, pins, steps 1 and 8, step states; `dssort.py`
  steps 3-5; `dsresize.py` step 6; `dscaptions.py` step 7; `dsworn.py` worn items; `dsfiles.py` dataset folders and
  files; `datasets_ui.py` (HTML renderers), `captioner.py`, `wdtagger.py`), `Training/` (`sdgui.py` one run, script
  options, monitor; `sdqueue.py` the queue; `sdloss.py` the loss; `sd_script.py` launch scripts, `sd_settings.py`,
  `Lora_Datatypes.py` presets per LoRA type, `Training_Recommendations.py` numbers per type and purpose), `Gallery/`
  (Collection: `lora_library.py` data and scan, `libcards.py` HTML + CSS, `libpictures.py` your pictures, `libsync.py`
  LoRA Manager files), `Settings/` (`settings_ui.py`, `ghupdate.py` updater), `Other/` (`gpusmi.py`, `lspaths.py` …),
  `manual/` (the built-in manual, Markdown + `img/`).
- `version.py`: VERSION, PARTS (every program file), RELEASE (version of each part), CHANGES (release notes).
- `selftest.py`: checks that must pass before every release (`python selftest.py`).
- `tools/`: release and test helpers (not shipped in the zip).

## Rules

- **Licence:** GPL-3.0-only, © 2026 L. G. H. Druidican. Every source file starts with
  `# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE` and has
  `__version__ = "…"  # LoRA Studio version, see version.py`.
- **A new program file** needs an entry in `version.py` PARTS and RELEASE, the header above, and the install
  lists if it is outside `program/`.
- **Versions:** `1.ddmmyy`, plus `b`, `c` … for further releases the same day. Never reuse a released number,
  except when the owner explicitly says a change belongs to an existing release.
- **Releases:** `tools/release.sh <version> "<text>"` (stamps, selftest, builds `dist/LoraStudio.zip`), then
  commit and push to `main`, and send the owner the zip. Tag pushes are refused by the session proxy: the owner
  makes the GitHub release by hand. Commit messages end with the attribution lines the session provides.
- **Never** put the owner's token files (`huggingtoken.txt`, `github_token.txt`) or anything from `userdata/` in
  the repo or a zip. When sharing, share only `LoraStudio.zip`, never a folder of the owner's.
- **Manual:** every user-visible feature is described in `program/manual/`. Screenshots are taken only from
  an invented demo world (a demo robot called *pip*, a throw-away HOME), never from the owner's real datasets,
  LoRAs or ComfyUI prompts. Back up the demo world before a session and restore it afterwards.
- **People in datasets:** face matching exists in ONE place, New dataset › *Find a person* (owner's decision
  2026-11-28, which replaced the earlier "never add face or likeness matching" rule): it compares faces with the
  reference faces the user picks, only to suggest which pictures to copy into a new dataset; the user decides. Do not
  spread it to other steps (sort, select, detailed scan, captions, Collection) unless the owner asks. Never rate how
  good a likeness is in a trained LoRA's pictures, and never suggest ethnicity, skin colour, age or body parts for
  character captions. Problems with such datasets get generic tool fixes only.
- **ComfyUI workflows** of the owner hold their own prompts: use only their settings (sampler, size, model),
  never copy or show the prompts.

## Working with the owner

- Ask clarifying questions before giving detailed answers (their stated preference).
- Commands and instructions for Ubuntu (apt), not Fedora. Their main machine: Ubuntu 26.10, RX 9070 XT (gfx1201),
  ROCm 10.x, so `amd-smi`, not `rocm-smi`.
- Short, plain answers; no code they have to edit by hand when a release can do it.

## Why things are the way they are

- **Python 3.12 via uv** in `.tools/python` (install.sh), because system Pythons broke installs on Windows/macOS.
  uv makes absolute symlinks, so `start.sh` repairs them, the venv, shebangs and settings paths when the folder
  was moved (`venv/.lorastudio-root` remembers the old place). The installer asks where to install.
- **requirements.txt has no versions** (owner's wish: latest nicegui, pillow, numpy, tensorboard, markdown-it-py,
  huggingface_hub).
- **GPU status:** `gpusmi.py` uses amd-smi on ROCm ≥ 10 (rocm-smi is gone there), rocm-smi before; install.sh
  writes the choice to `features.json` `gpu_tool`. amd-smi's JSON differs between versions: keys matched loosely.
- **PyTorch / ROCm builds** (1.191126g, owner's choice): Settings › Updates lists every stable build on AMD's index
  (`venvcheck.look` → `builds`), any one can be installed (`venvcheck.upgrade`, GPU test, undo, Go back);
  `venvcheck.rocm_notice` warns (Health check, Home) when `/opt/rocm*` is newer than the training ROCm.
  install.sh: a new install takes the NEWEST stable build (`pick_amd_torch`; `--torch`, `--tested-torch`, fallback
  to the tested pins); a re-run keeps a working ROCm build.
- **Phone page** (1.191126h): `/m` is plain HTML (`UI/mobile_page.py`, no NiceGUI/websocket) polling `/m/status`
  (ETag, 10 s running / 60 s idle, paused when hidden), `/m/sample` (newest sample, 640 px JPEG), POST stop / after /
  start; data in `Other/mobile.py`. Behind `login.allowed()` (also guards `/pic` and the file route now);
  `/login?next=/m` returns there. Address shown in Settings › Start and network (`mobile.phone_text`).
- **Updater** (`ghupdate.py`): channel *Releases only* (default) or *Betas too*; the token is never sent along a
  redirect to another host (codeload); *Test token* explains each failure.
- **WD tagger writes every tag** for characters and worn items; step 7's *tags → trigger words* card moves the
  ticked ones into the description (undo: *Put them back*). Earlier versions left trait tags out, which hid
  information and errors. A failing WD tagger must always show its error, never "done".
- **Caption sets:** one per caption style (`IMG.txt`, `IMG.<style>.txt`); every launch script gets
  `--caption_extension` of its own set (`dscaptions.caption_ext`). Anima, FLUX and Chroma read both styles: step 2
  chooses tags / sentences / both, step 9 picks the set per script (`train_style` in the dataset's meta).
  musubi pairs captions by cutting ONE extension (IMG.sentences.txt never matches IMG.png), so musubi scripts link
  the pictures into `cache/<name>/images/<repeat folder>` with the chosen captions as IMG.txt (`CAPTION_EXT`).
- **Step order** (1.111126h): 1 Folder, 2 Setup, 3 Usable scan, 4 Sort, 5 Select, 6 Watermarks and size, 7 Captions,
  8 Review, 9 Train. Setup comes first because the scan judges sizes for the LoRA types; its card shows missing model
  files (downloaded in the background by `hfdownload.start_background`, also used by step 9) and the LLM's state.
  The redesign plan (moderate + bold) is in the walkthrough document's Usability tab; built release by release.
- **NiceGUI pages** (1.131126c): each page is `UI/pg_<key>.py` with `build(shell)` returning an object with
  `on_show(**kw)`; `shell.go(key, **kw)` switches tabs. The old HTML renderers (`datasets_ui`, `training_ui`,
  `settings_ui`, `lora_library`, `home`) stay as plain functions; clicks inside their HTML call `lsSend(box, v)`,
  which `shell.BRIDGE_JS` turns into the NiceGUI event `ls_<box>` (also `lsSetNav`, `lsGoQueue`, `lsGoRun`,
  `lsOpenLora`, `lsManual`). Messages from logic: `Other/notify.py`. Live parts are `ui.timer`s that redraw only what
  changed. Pictures are links (`widgets.pic_url`, `lspaths.file_url` inside `widgets.allowed_roots`), never data.
- **Home** (`UI/pg_home.py`, data in `Other/home.py`): Just trained (the last queue, `comfytest.last_batch`: one LoRA →
  test pictures of the best save point and the final file, several → the final file of each, `comfytest.WHICH`),
  Training now, Continue (`home.remember`), Needs a look, Last results. The top **?** opens the manual (all chapters,
  pictures) at the chapter of the current tab.
- **The left menu** (1.201126e, `UI/sidemenu.py`): one `ui.left_drawer` for the whole program, foldable to icons
  (Quasar mini; `app.storage.user["menu_mini"]`); each page fills `with shell.menu.section(key):` and `shell.go` /
  `changed` show it. Pages draw their menu in `draw_menu()` (counts, active item, ✓ / ! states). The top tabs stay.
  Datasets: search + filters + the dataset list as a grid (`.ds-egrid`); an open dataset shows its steps (step 1 is the
  overview of all steps) and Train / Results / LoRA. Collection: search, Pictures / Status / Maintenance,
  the filters and an open LoRA page's parts (`tab_panels` without tab bars). Settings: the five groups. Home: the cards
  and Continue. The old stepper, part bar and sub-tab bars are gone.
- **The dataset page**: five parts: Prepare (steps 1-8, reopens at `prep`), Train (step 9,
  `UI/ds_train.py`), Results (`UI/ds_results.py`), Review and export (step 12) and LoRA (cards → `lsOpenLora`).
  ds_box actions `part|`, `dspart|ds|n` (Collection tiles), `run|log` and `review|log` (status strip, Home).
- **Review and export** (1.271126, `UI/ds_review.py`, logic `Training/lmexport.py`, dataset part step 12, menu *Next*):
  opened by the status strip after a run (`shell.go("datasets", review=log)`, failed runs → Results) and Home › Just
  trained. One row of test pictures per save point (`comfytest.results`; `make` reuses pictures of the same file and
  prompts, "around" adds more); export = the chosen file becomes the run's final file (owner: NEVER the epoch in the
  name; the old final becomes `-0000NN` unless cleaned up), `HK.copy_lora` into the LoRA folder, `.metadata.json` +
  `.preview.png` next to it, the whole row as LM example pictures (`<example_images_path>/<sha256>/custom_ls<sha6><nn>`
  + `civitai.customImages`, LM's own format), the dataset's card the same, Completed, rating, then `check_step`.
  It replaced Results' Keep this one / Copy a file (removed).
- **Fixed features** (1.271126, `Data/fixedfeat.py`, step 2 card `ds_steps.FixedCard`, step 8 `fixed_check_card`):
  your word + wrong words, meta `fixed`; always "part of the trigger": taken out of every caption when written
  (`dscaptions.write_set` / WD write via `FX.strip`, `sd_prepare.oc_preview`), the LLM told (`captioner.PURPOSE["fixed"]`,
  `dscaptions.tell_fixed`); a gender word among them drops the class word (`FX.class_word`). Never suggest features.
- **Find a person** (1.281126b, `Data/facefind.py`, card `UI/ds_newface.py`, a toggle on the New dataset page): the
  InsightFace buffalo_l models (SCRFD det_10g + ArcFace w600k_r50, ~190 MB in `userdata/pictools_models/faces/`,
  downloaded from InsightFace's GitHub release on first use; non-commercial research licence, see NOTICE) run with
  onnxruntime (requirements.txt) in LoRA Studio's own venv, on the CPU (ROCm/MIGraphX/CUDA providers used when the
  onnxruntime build has them). Pillow only, no OpenCV (alignment = Umeyama in numpy + `Image.transform`). A picture's
  score = best (its face × reference face) cosine; default line 0.40 (same person ≈ 0.5-0.99, others < 0.25);
  faces under 40 px ignored. Faces per picture are kept in memory (`_SEEN`, path + mtime), so adding a reference face
  rescores at once; small face crops in `userdata/gui_cache/facefind/`. Clicks flip a picture (`fftog|path` → route →
  `on_fftog`). *Make the dataset* = `dsflow.create(pictures=…)` (copies, captions too), then step 2; `FF.unload()`
  frees the memory.
- **Rough sort** (1.281126c, `dssort.rough_run` / `rough_undo`, step 4 `ds_steps.rough_card`): more than
  `ROUGH_FROM` (300) pictures → offered before the full sort (owner: the LLM per picture takes hours). No LLM:
  `DC.technical` + `pictools.analyze` (cached, so the full sort reuses it); score = quality + sharpness/size
  percentiles, a character wants one person; greedy variety by CLIP embedding (alike > 0.80 costs); pins win; keep =
  2× the top of `suggest_size`'s range; the rest via `trim.move_to_reserve`, listed in `.lsflow/rough.json`;
  undo moves back only those (`trim.move_back(only=)`).
- **Sideways pictures** (1.221226n, `dsrename.sideways` / `upright`): sd-scripts' `library/utils.load_image` never
  applies the EXIF orientation (checked in its code), while LoRA Studio shows pictures upright everywhere. `upright`
  turns tagged pictures in the file (tag removed, originals to _originals, *.npz deleted) on dataset open (after
  `renumber`) and in `sdgui._start_run`; waits while the dataset is busy.
- **Set aside pictures with …** (1.221226l, `Data/dsfilter.py`, card `ds_steps.filter_card` under Pick for me):
  ready-made choices `CHOICES` (several people = the sort's own LLM question `DC.content`, answers shared through
  `sd_prepare._dc_cache_load`; black and white = Cb/Cr spread < `MONO_SPREAD`, sepia too); found pictures to _reserve,
  listed in `.lsflow/filter.json`, `undo` moves exactly those back; 📌 Always pins stay. Owner 2026-12-21: inside a
  dataset, move aside, ready-made ticks.
- **Test pictures** (1.221226j/k): the LoRA is staged as `_lorastudio_test/<stem>_<hash of size+time>` (ComfyUI keeps a
  loaded LoRA by name: same name = old LoRA); test prompts = the captions of the script's own caption set, always with
  the trigger (`_with_trigger`), re-picked when those captions change; reused pictures need the same file `_stamp`.
  A normal 'Save' workflow is read by name (`_name_widgets`: widget markers, else ComfyUI's /object_info; `unnamed`),
  one without a model loader is refused. Templates for the owner: `tools/make_test_templates.py`.
- **Built-in test workflows** (1.221226p, owner 2026-12-25): SDXL, Illustrious, Pony, Anima and Qwen-Image come from
  `comfytest.OWN` = the settings of the owner's own workflows (never his prompts; quality words = the first line of
  his positive, his choice; negatives kept), made in code by `own_builtin` (files found by name in ComfyUI's lists,
  `_by_name`; missing ones named), used by `workflow()` for a family without its own; the old sdxl/illustrious/pony
  json files are gone (OBSOLETE). Qwen-Image is family `qwen` (type `qwenimage`). The reader follows ComfyUI's Switch
  (`_switch_branch`), reads `PixaromaResolution` sizes and keeps speed LoRAs (`SPEED_LORA`, `_speed_loras` →
  `extra_loras`, LoraLoaderModelOnly before the shift in `graph`). Test strength stays 1.0 (owner).
- **Video memory before every queue run** (1.221226q, owner 2026-12-25: the second run of a queue logged him out to
  the login screen, everything dead): `sdqueue.make_room` now runs before EVERY item, not only when the base model
  changes (after_run's test pictures left ComfyUI's models loaded); `_free_others` also runs before `idle` is measured
  at the queue's start. Likely an amdgpu reset from VRAM overcommit; not proven on his machine.
- **Settings › Updates** (1.221226r, owner's mockup 2026-12-25, canvas artboard `Updates.dc.html`): `set_panels.panel_updates`
  = one list (`row`: LoRA Studio via `GH.check`, Trainers via `updater.STATUS`, PyTorch / ROCm via `VC.LAST` / `NEWER`),
  one *Check for updates* (all three; nothing online by itself), one log (`busy`), *Last update* from
  `selfupdate.backups()`, and a folded *More* (channel, token, zip, other PyTorch builds, roll back / go back, restart).
  `venv_card` is gone (merged in). CSS `.up-*` in theme.css.
- **Chroma test pictures** (1.010127c, owner's Chroma workflow 2027-01-01): `comfytest.OWN["chroma"]` (GGUF: `LoaderGGUF`
  with `gguf_name` via `unet_input`, `ClipLoaderGGUF` type chroma, FLUX ae, Euler/beta, 10 steps, CFG 1, shift 1,
  `t5_options` → a T5TokenizerOptions node after the LoraLoader). The reader also reads SamplerCustomAdvanced
  (`_custom_sampler`: CFGGuider/BasicGuider, KSamplerSelect, BasicScheduler); the test graph stays a KSampler.
- **LoRA types you use** (1.010127b, owner 2027-01-01: tick list in Settings, hidden everywhere, a dataset keeps its
  own): `sd_script.hidden_types` / `set_hidden` (userdata/hidden_types.json) / `shown_choices(keep=)`, `dsflow.types_in_use`;
  panel `set_panels.panel_types` (first in g_train); filtered in step 2, Model files (type select + picks_card), the
  test-picture family cards, `machinecheck.check_models`, `scanner` suggestions. `type_choices` stays complete (labels).
- **A copy of each run's launch script** (1.301126): `sdgui._start_run` keeps `gui_logs/<log>.sh` next to the run log;
  `training_ui._log_script` falls back to it when the script is gone (owner: MEGAsync moved one away, and the run
  vanished from Results, test pictures and Review), `sd_script.script_home` gives the copy its original dataset
  (`copy_origin` reads the log's `##LS_SCRIPT`), `_start_run` refuses to run the copy.
- `tools/make_test_world.py` makes an invented world with a pretend sd-scripts (runs end to end in seconds, writes a
  loss log, so Results and the manual pictures look real).
- **Class word** (step 2, characters): sentence captions begin "trigger, a <class word>, …" (`captioner.with_class`).
- **Detailed scan** (`Data/detailscan.py`, characters, on per dataset in step 4): an extra LLM question per
  picture, coverage over the kept pictures, suggestions in step 5 (add / upscale / sharpen / crop into a new picture),
  done only when ticked. Upscales go through the owner's ComfyUI workflow (`Training/comfyupscale.py`: UI or API
  format, SeedVR2 size and noise set per picture), else the picture tools. Judges visibility, never identity.
- **Your pictures made with the LoRA** (1.201126f, step 5, every purpose, `gapfill.own_pictures` / `own_scan` /
  `own_add`, card `ds_gapfill.own_card`): your ComfyUI pictures with this dataset's LoRA alone (Collection picture
  index); you tick which the LLM scans (the sort's questions, answers in `.lsflow/gapfill/found_cache.json`), then which
  join the repeat folder as copies `own_<framing>_N`, pinned keep, counted as LoRA-made (`share_note` warns > 25 %).
- **Worn item** purpose (clothes / equipment / jewelry): kinds and places, *Make the words the same*, balance check;
  the sort finds the item with OWLv2 (`pictools.find_items`, kind words), Select adds `closeup_*.png` where it is
  small (`dsworn.add_closeups`), *Weight per kind* links the pictures into `.lsflow/kinds_view/<rep×w>_<kind>` in the
  launch script (`dsworn.kinds_block`, plan counts `n_eff`).
- **Test-picture workflows** per family (`comfytest.FAMILIES`: sdxl, illustrious, pony, noobai, vpred, anima, zimage;
  Illustrious/Pony fall back to the SDXL one; built-ins in `Training/workflows/`, written by `tools/make_workflows.py`).
  NoobAI-XL types `noobai` (EPS) and `noobai_vpred`. The caption consistency check was removed (1.151126h).
  Z-Image (1.211126b): `zimage_builtin` builds the workflow in code from ComfyUI's own lists (Turbo int8/fp8 first,
  Qwen3 4B, ae; res_multistep, CFG 1, 8 steps, shift 3), Base LoRAs (`zimagebase`) are tested on Turbo. Workflows keep
  their loader nodes (`unet_node` / `clip_node`, GGUF) and shift (`ModelSamplingAuraFlow`). `check_models` finds
  renamed or moved model files (1.211126). Turbo recs v1.3: `shift` per purpose (3.0 character/concept, 2.0 style),
  tried by the owner: works, at strength 1.3 (`comfytest.STRENGTH`).
- **The look of the result** (`Data/lean.py`, 1.191126e): the sort asks the LLM the kind of each picture (photo,
  drawing, 3D, painting → `.lsflow/medium.json`); training adds words for that kind behind every caption
  (`--caption_suffix`, musubi `CAPTION_SUF`; Pony photos lose `source_anime`); per LoRA type a lean (step 7 card, step 9
  row, meta `lean`) puts those words in the negative (own style) or the prompt (Photo) of test and sample pictures.
  Words from the model cards (Danbooru tags; Pony V6 has no photo source; Anima does not do realism).
  Scripts carry `# lorastudio-look: {json}` (`lean.mark`), read by the training card (`look`, CARD_VERSION 3) → LoRA
  page *How to use it*; step 9's *Use the chosen look* (`lean.rewrite`) does the words and the comment. The
  text-encoder freeze of 1.191126f was removed in 1.201126 (owner: his tested setup trains them at 5e-5).
- **Quality words:** Pony trains with `score_9, score_8_up, score_7_up, source_anime` as `--caption_prefix`
  (keep_tokens raised to cover them), Illustrious with `masterpiece, best quality` as `--caption_suffix`; caption
  files stay untouched; new sample prompts get them too.
- **SDXL / Illustrious / Pony characters: dim 32, alpha 32** (1.071126c). The owner's test: 32/16 learned at half
  strength and was clearly worse. Anima characters use 16/16. Since 1.091126 SDXL-family characters also train the
  text encoders at 5e-5 (owner 2026-11-20: training them "makes a MAJOR difference"). Illustrious / NoobAI / Pony
  characters (`RECS["sdxl"]["character"]["tested"]`, 1.201126d): batch 1 (`cfg["batch"]` → `suggest_settings`),
  16 epochs, text encoders trained, no `--clip_skip` (does nothing for these LoRAs; `fix_flags` leaves a hand-written
  one alone); FLUX / Chroma characters rank 32/32, 1600-3000 steps; Z-Image Base is its own
  type (no adapter).
- **SDXL photo recipe** (1.221226m, owner 2026-12-21): plain SDXL (not Illustrious/NoobAI/Pony) with the look Photo
  (`lean.lean_of`, the default for plain SDXL) gets `RECS["sdxl"]["character"]["photo"]` via `recipe(…, look)`: alpha
  16, UNet only (`--network_train_unet_only`, no `--text_encoder_lr`), 1000-1800 steps, lr 5e-5 (1.221226o: at 1e-4 the
  owner's LoRA still looked right only at strength 0.6-0.8). The owner's Juggernaut character
  (anime recipe, 32/32 + TE 5e-5, 1824 steps, clean loss) came out crooked/warped and looked right at strength 0.6.
  Untested as a recipe; `tuned_cfg(…, ds)` passes the look; an old own Training_Recommendations.py without `look` still works.
- **MOSS-Image** (1.301126e, type `moss`, sd-scripts `moss_image_train_network.py`, `networks.lora_generic`): the
  ComfyUI `*_int8_convrot` files ARE trainable here (sd-scripts detects them; DiT + TE ≈ 9 GB), a bf16 DiT gets
  `--convrot_int8` (`Training_Recommendations.apply`). The W4A8 GPTQ text encoder (ComfyUI's default) is not:
  `model_guide` kinds `moss_image` / `qwen35_9b` / `qwen35_gptq` (+ `quant`, IDENT_VERSION 8), and
  `sdgui.MODEL_NEEDS` (was VAE_NEEDS) refuses the run. Downloads: Comfy-Org/MOSS-Image (base int8, qwen3.5 int8, VAE
  small). Test pictures: `comfytest.moss_builtin` (owner's ComfyUI MOSS workflow settings only: SFT int8, er_sde/simple,
  25 steps, CFG 2.5, SkipLayerGuidanceDiTSimple 22 for 0-0.5, EmptyFlux2LatentImage; wf keys `latent_node`, `slg`).
  Character recs 32/32, 1e-4, 1400-2800 steps: untested (template). 1.301126f: `read_workflow` also reads
  'Export (API)' files (`_from_api`) and keeps `ModelAttentionBackend` (wf `attention`); the owner's own MOSS workflow
  is meant to be imported on the MOSS-Image card.
- **musubi VAE check** (1.010127, owner's FLUX.2 klein script pointed at the FLUX.1 ae.safetensors): `sdgui.MODEL_NEEDS`
  also covers `flux_2_train_network.py` (`flux2_vae`, 32 ch) and `zimage_train_network.py` (`flux_ae`, 16 ch);
  `_script_value` resolves `--vae "${VAE}"` through the script's `VAE="…"` line.
- **Wrong VAE checks**: `model_guide.identify` calls a 5-D VAE `qwen_vae` only with 16 latent channels (the 64-channel
  `qwen_image_2.1_vae` is "unknown", IDENT_VERSION 7); `sdgui.model_problem` (MODEL_NEEDS) refuses an Anima run with any
  other VAE before it starts (1.261126). musubi types check their files in stage 1 (1.211126c).
- **NaN** (1.141226-1.191226): sd-scripts' avr_loss is a running TOTAL (logging_util.LossRecorder): after one NaN step
  it stays NaN for the rest of the run (1.141226/1.151226 wrongly assumed it recovers after an epoch, so 1.151226 could
  stop healthy runs). Since 1.191226: avr NaN only sets `nan_at`; `sdloss.check_nan` (every 30 s from the reader, and
  `final=True` after exit) reads loss/current from the run's TensorBoard files (`run_tb_files`): NaN steps followed by
  finite ones = `nan_ok` {bad}; `NAN_TRAIL_STOP` (20) in a row or `NAN_EVENTS_STOP` (5) in all = `nan_stop` → SIGINT
  to that run, then `Other/troublezip.make` writes `<dataset>/nan_reports/<log>.zip` (1.211226; userdata/reports when
  the dataset is unknown) and `sdgui._nan_ask_claude` → `Training/nanlearn.analyse` (owner 2026-12-21): Claude
  (`nanlearn.MODEL`, API key in shared-llm/claude_key.txt, switch `auto`) reads the zip, answers ONE `CAUSES` key +
  fixes limited to `KEYS` (checked: bash), written to `<log>.claude.md`, the run log and userdata/nanlearn.json;
  same cause for a type in 3 runs or 2 datasets → Home offers it (owner: suggest, one click), *Use* = `use` per type,
  applied in `make_plan` after `_speed` (`apply_cfg`, comment in the script), *Undo*, *Not now* = `dismissed`. `savepoint.per_epoch` uses loss/current
  (finite means). Owner 2026-12-14/19: SDXL-family runs get single NaN steps since the sd-scripts update for MOSS (its
  requirements brought transformers 5.17); training continues fine after them. Cause not proven.
- **Recommended models** (1.221226f, owner 2026-12-21, `Settings/modelpicks.py`, card `set_panels.picks_card` on
  Model files): `PICKS` per type (photo picks from the insiderllm.com photorealism guide; other types = their KNOWN
  base), HF files found by pattern in the repo tree (`hf_file`), Civitai = the newest version's primary file
  (`civitai_file`, key in userdata/civitai_token.txt, never in backups/zips); training base only (owner). EVERY
  download (also `hfdownload.fetch`) is stored in `<dataset folder>/_models/<kind>/` (`hfdownload.store_root`,
  `dest_for`) with a symlink from the models folder / slot folder (`link_in`, never over a real file); slots point
  at the _models file; `model_picks.json` remembers the pick (`chosen`).
- **Never sample without prompts:** sd-scripts crashes at the first sample when `--sample_every_n_epochs` has no
  `--sample_prompts`; `sdgui.fix_flags` removes it when saving, when a form field is applied and when a script runs.
- **Training stops the LLM** to free video memory (`llmlink.free_vram`); it starts again when a step needs it.
- Model choice matters as much as settings: the owner trains and generates Illustrious LoRAs on
  Illustrious-XL v0.1 by choice. Watermarks in training pictures are learned; step 6 removes them, but check.

## The shared local LLM (Lemonade, since 1.281126d)

- Ollama is gone (removed from Odin by the owner). The local LLM is **Lemonade** (AMD's open-source server, llama.cpp
  with Vulkan or ROCm), shared with **RPGAssistant**. `program/Settings/llmlink.py` is the SAME file as RPGAssistant's
  `app/llmlink.py` (only the header lines differ): change both together, and release both programs. `ollamactl.py`
  kept its name and functions on top of it; the features key stays `"ollama"`.
- **Off by default:** nothing at boot (the package's `lemond.service` is disabled). `llmlink.urlopen` (used by
  `captioner._req`, the one way every LLM request goes) starts it for a question and never for a model list (answered
  from the last list seen). It stops after the idle minutes (default 10; any request, also from Lemonade's own page,
  counts via `/v1/stats`) or when the last program closes (`register` in `lora_studio.main`, one file per program in
  `clients/`). A server not started by the programs is only emptied, never stopped.
- Shared files: `~/.config/shared-llm/` (`settings.json`: port 13305, backend vulkan, ctx_size 8192, idle_minutes,
  default models, roles; `state.json`; `clients/`; `lemond.log`). llmlink writes our keys into Lemonade's own
  `~/.config/lemonade/config.json` before it starts `lemond` as the user.
- Requests stay Ollama's API (Lemonade answers `/api/chat`, `/api/tags` …). `urlopen` points them at the shared server,
  maps old Ollama names and unknown names to the defaults (`resolve`), downloads a missing default model first, and
  sends `/api/generate` as `/api/chat`. Compare names with `llmlink.same` / `find`: Lemonade lists `user.Name:latest`
  (1.291126 fixed a health check that said the model was missing).
- **Default models** (the two the owner had in Ollama): `user.Qwen2.5-VL-7B-abliterated` (default, mradermacher
  Q4_K_M + mmproj) and `user.Qwen2.5-VL-7B-Instruct` (ggml-org Q4_K_M + mmproj). One model in video memory at a time.
- **Install:** `install.sh` (PPA `ppa:lemonade-team/stable`, service disabled, `llmlink.py install` for the models,
  `llmlink.py menu`), the setup page step 6, Settings › AI helpers › Install Lemonade (`llmlink.install`, pkexec).
- **Menu icon** *Lemonade (local LLM)* (1.291126b, `llmlink.install_menu`, also on every start): a copy of llmlink in
  `~/.local/share/shared-llm/`, `.desktop` + own lemon SVG, action "Stop the local LLM". `llmlink.py open` starts the
  LLM and opens its page in an app window (Brave / Chromium / Chrome, flatpak too); `llmlink.py watch` keeps the idle
  stop when no program runs.
- **RPGAssistant asks Claude on Linux too** since its 3.10.0 (`llmlink.use_claude()`, in-program on Linux: no port, so
  this program's Lemonade is never touched); LoRA Studio does not call it and keeps Lemonade on Linux (1.131226).
- **The operating system decides** (owner, 30 Nov 2026, 2.301126i / LoRA Studio 1.301126j; "if MACOS or WINDOWS
  use CLAUDE API, if linux use LLM"): `llmlink.CLAUDE = MAC or WINDOWS` (`LLMLINK_CLAUDE=1` / `LLMLINK_MAC=1` for
  tests). Linux = Lemonade; macOS and Windows = a **Claude bridge**, each computer with its own key (Windows in
  `%APPDATA%\shared-llm\claude_key.txt`). Nothing saved in the settings changes it: the "another computer" /
  sharing settings (`where`, `server`, `share`, 2.301126c-h) were removed, because a saved `where: other` made Linux
  ask the Mac's Claude and the Mac ask for Lemonade. Old keys in settings.json are ignored. The bridge
  (`bridge_start`: a ThreadingHTTPServer in the program on the LLM's port, 127.0.0.1 only) answers
  Lemonade's/Ollama's API (/api/tags lists Claude + the default names so nothing is pulled) and asks `claude_chat` →
  Anthropic Messages API (`claude-haiku-5-5`, no temperature, format json → a system line, fences stripped, usage
  counted in state.json). Key file 0600, never logged. Bridge errors are 502 {"error"}, raised by `urlopen` as
  LLMError. Tests: `LLMLINK_CLAUDE_URL` (a pretend Claude); selftest `_claude_bridge` sets `L.CLAUDE`.
- Settings › AI helpers (`set_panels.panel_ai`): status, start/stop, idle, backend, context, models, old models found
  (`llmlink.discover`), log. The manual picture `set_ai.jpg` still shows the old Ollama panel: retake it from the
  demo world. Ideas for later Lemonade features (model search, Vulkan/ROCm speed check, upscale fallback, image
  drafts): only when the owner asks.

## Speed

NiceGUI updates only the elements that change, so the old Gradio tricks (joined loaders, livepoll, the shared timer)
are gone. Keep it that way: build a step's controls when it is opened, redraw HTML parts only when their HTML changed
(`set_html` in the pages), and run slow work with `run.io_bound` or `widgets.stream`. `script_type` is cached per file.

## Cleanup (1.261126b, 1.271126b)

Stage 1-3 of the owner's cleanup (2026-11-26): dead code removed (Gradio leftovers, the old caption writer `oc_run`,
unused constants and imports), script options read and written only through `sd_script.form_value` /
`sd_settings.set_arg` / `sdgui.set_switch` / `drop_arg` / `append_args`
(compare.py and profiles.py had their own regexes), one safetensors header reader (`model_guide.read_header`; the
copies inside generated bash scripts stay, they run in the trainers' venvs). The `_sg()` helpers differ on purpose
(some return None when sdgui is not loaded). Measured at the owner's size (80 datasets, 200 LoRAs): start 1.4 s, every
page under 0.3 s, 0.2 % of a core idle: no speed work needed.

Stage 4 (1.271126b, owner 2026-11-27): lora_library, sdgui and dsflow split by topic (see the file list above) with
EVERY caller rewritten: no re-exports, a name lives in one module and is used as `<module>.<name>` (sdgui's old
re-exports of sd_script / sd_prepare / sd_settings are gone too). Done with an AST tool that follows imports, getters
(`_sg()`, `sg()`, `_F()`, `_LL()` …, also `F.sg()`) and names assigned from them; modules passed as parameters
(machinecheck's `G`, mobile/statusbar's `sg`) were fixed by hand. Lazy `import x` inside functions where the caller
used a getter (kept: those files avoid importing sdgui at their top). New modules import their source module as `F` /
`S` / `LL` at the top; sdgui imports sd_script / sd_prepare / sd_settings / sdqueue after its own names (they import
sdgui). Never remove an import marked `# noqa: F401` (pyflakes ignores noqa): stage 4 did, and the phone page
(its routes come with `import mobile_page` in lora_studio.py) was gone until 1.281126. Check after such work: pyflakes on every file, and that every `<module>.<name>` in the repo exists. The tool:
`tools/refactor/` (split.py move / unexport, check_attrs.py, cleanup.py; not shipped).

## Testing

- `python selftest.py` (use the program's venv). It also starts the program once with `LS_PAGE_CHECK=1` (no login,
  queue or updates) and opens the page.
- `tools/run_test_app.sh <work folder> [port]`: a copy of the app with its own HOME, a pretend Lemonade
  (`tools/fake_lemond.py`, put on PATH as `lemond`) and the old pretend Ollama (`tools/fake_ollama.py`); `tools/fake_comfy.py` and `tools/fake_github.py` pretend ComfyUI and a GitHub release.
- Browser checks with Playwright (chromium). Don't use `pkill -f` / `pgrep -f` with a pattern that also matches
  your own shell command; it kills the shell. Use `fuser -k <port>/tcp` or `ps … | awk` with a precise pattern.

## Open

- **LoRA Studio 2, the overhaul (owner approved 2026-12-21):** mockups in the design canvas
  https://claude.ai/artifact/MscnEfpGJBmD3ur7Xik9RC (Home, Dataset › Pick / Prepare / Train & review, Collection,
  Settings). Dark studio look (near-black panels, amber #f0a92a, teal #3fb8a5 for done, Inter + JetBrains Mono).
  4 areas (Home, Datasets, Collection, Settings; the Queue = an activity strip on every page). Dataset: 4 stages
  (1 Gather = folder + setup + Find a person; 2 Pick = usable scan + rough sort + sort + select, one picture wall with
  "Pick the best"; 3 Prepare = watermarks/size + captions + look + review checks + tags across the dataset; 4 Train &
  review = plan, runs, test pictures per save point, export). Helpers in a drawer. Settings 12 groups → 5 (Health,
  Folders and start, Trainers and models, Helpers, Care). REMOVE: Compare settings, Settings profiles, Speed test,
  Insights. KEEP the phone page (owner checks training on it). NEW: sort in Datasets and Collection (name, last
  changed/trained, stage/status, rating, size); pictures renamed `<dataset>_001` … for new imports, existing datasets
  and pictures found later, when the dataset opens, never while a run uses it (captions, pins, .lsflow caches follow).
  Release order: 1 look + areas (1.221226, DONE: theme.css dark only via `ui.dark_mode(True)` + `ui.colors`, the theme
  is a plain <style> in the head because NiceGUI's add_css layer loses to Quasar's !important (text on amber buttons is
  coloured on `.q-btn__content`); header = logo, 4 tabs, `shell._activity` pill + machine meters, ?, power; the Queue
  is `shell.qdrawer` (right drawer, `shell.go("queue")` / `open_queue`, pg_queue without a menu, ticks only when open);
  Settings = `settings_ui.NAV` five groups `g_*`, a group shows all its panels, a panel key scrolls to it; Sort in
  the dataset list (`pg_datasets.SORTS`, remembered in user storage) and the Collection (`render_gallery` sort)),
  2 stages + Pick + renaming (1.221226b, DONE: `dsflow.STAGES` / `STEP_TAB` / `stage_of` / `stage_states` /
  `stage_home`; the step numbers stay the page state; `datasets_ui.bar_html` = name + stage pills (`stage|n`) + the
  stage's tabs (`step|n`); the left menu shows the 4 stages; Pick opens on Select (5) with `ds_steps.pick_card`
  (Pick the best = `dssort.sort_all`: rough sort when > ROUGH_FROM, sort, detailed scan; step 4 uses it too) and the
  Helpers expansion (detailed scan, gap fill, own pictures); `Data/dsrename.renumber` on every dataset open
  (`pg_datasets.go`), texts say "Pick › Select" etc. instead of step numbers), 3 Prepare (1.221226c, DONE:
  `dsflow.prepare_checklist` → `datasets_ui.checklist_html` on top of tabs 6/7/8 (`ds_steps.checklist`,
  `page.refresh_checklist`), `dstags.spellings`; Review in three columns: folder + checks | editor + pictures | tags),
  4 removals (1.221226d, DONE: Compare settings, Settings profiles, Speed test and Insights are gone, with their
  plan hooks (`make_plan` applies only the NaN fixes now), the phone page's rating, their selftests and manual parts;
  the files are in `selfupdate.OBSOLETE`; the LoRA usage numbers moved to `libpictures.usage_of`; old `_compare/`
  folders on disk are still skipped by the listings). Stage 4 keeps its four tabs (Train, Review and export,
  Results, LoRA files), 5 Collection + pictures (1.221226e, DONE: a tile opens a side panel (`pg_collection.open_tile`:
  each type's versions, Open, Delete older versions, Open the dataset, Train a new version); 21 manual pictures retaken
  dark from the demo world with `tools/manual_shots.py`; still light/old: workflow, good_bad, framing, fixed, rough,
  step5_gaps, own_pics, step7_look/tags/worn, run states, results/review, lorapage, delete, set_models, set_comfy,
  set_updates, set_github, install pictures).

- **NiceGUI (owner decided 2026-11-13):** done as a complete redo. 1.131126c tested by the owner on real hardware
  (training, ComfyUI test pictures, amd-smi values, update and install all fine) and published as the normal
  release. The Gradio version is kept on the branch `old`. Plan and decisions: `docs/NICEGUI_PLAN.md`.
- **Redesign, bold part (owner approved 2026-11-11):** done (Home, the dataset page, Queue, Insights in the
  Collection, the ? manual with new pip pictures). Every release removes the code it replaces (owner: no leftovers,
  no loops). The plan and the task walk-throughs are in the owner's walkthrough document (Usability tab) and the
  "LoRA Studio flow" whiteboard.

- Owner 2026-11-26: amd-smi values, the WD tagger, the Z-Image speed test and the hand-fixed LoRA folder all work; the
  features of 1.191126-1.241126 (phone page, Compare settings, look, ROCm builds, own pictures, profiles, shutdown)
  "work as the feature they are now". Z-Image Turbo: the current settings work, strength 1.3 is needed; no more
  Turbo experiments (Base for characters, 3000 steps, mixed sizes) unless the owner asks. The old failed-run manual
  picture stays as it is (owner: ignore). RPGAssistant is handled in its own thread, not with LoRA Studio.
