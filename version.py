# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The version of LoRA Studio and of each of its parts.

Form: <release>.<ddmmyy>[letter]
    1.241026   release 1, made 24 Oct 2026 (the first version with numbers)
    1.051126b  a later update of release 1: the date of that update and a letter at the end (b, then c, ...)
Every part carries the version of the update that last CHANGED it: __version__ in the Python files, a "LoRA Studio
version" line in the .css and .sh files. A part that an update does not touch keeps its older version, so
Settings › Version shows what each update changed. RELEASE below says which version each part must have in this
release; a part with another version (or missing) was left behind by a half-done copy and is shown with a warning.
"""
from __future__ import annotations

import re
from pathlib import Path

__version__ = "1.301126d"
VERSION = "1.301126d"
# the version each part has in this release (written by the release script; a part not listed: VERSION)
RELEASE: dict = {
    "lora_studio.py": "1.281126d",
    "version.py": "1.301126d",
    "program/lspaths.py": "1.201126e",
    "program/Training/sdgui.py": "1.301126",
    "program/Training/sd_script.py": "1.301126",
    "program/Data/sd_prepare.py": "1.281126d",
    "program/Training/sd_settings.py": "1.221126",
    "program/Data/datasets_ui.py": "1.291126",
    "program/Data/dsflow.py": "1.281126d",
    "program/Data/facefind.py": "1.281126b",
    "program/Training/training_ui.py": "1.301126",
    "program/Settings/settings_ui.py": "1.291126",
    "program/Gallery/lora_library.py": "1.271126b",
    "program/Training/comfytest.py": "1.271126e",
    "program/Training/speedtest.py": "1.281126d",
    "program/Training/speedjobs.py": "1.221126",
    "program/Training/comfyupscale.py": "1.281126d",
    "program/Training/comfyinpaint.py": "1.151126f",
    "program/Settings/scanner.py": "1.191126d",
    "program/Data/lean.py": "1.281126d",
    "program/Other/mobile.py": "1.201126c",
    "program/UI/mobile_page.py": "1.201126c",
    "program/UI/sidemenu.py": "1.201126e",
    "program/Training/profiles.py": "1.261126b",
    "program/Training/compare.py": "1.261126b",
    "program/UI/cmp_ui.py": "1.261126b",
    "program/UI/scan_panel.py": "1.191126d",
    "program/Data/detailscan.py": "1.281126d",
    "program/Data/captioner.py": "1.291126",
    "program/Data/wdtagger.py": "1.281126d",
    "program/Settings/ghupdate.py": "1.011126",
    "program/Settings/hfdownload.py": "1.171126",
    "program/Settings/ollamactl.py": "1.281126d",
    "program/Settings/llmlink.py": "1.301126d",
    "program/Data/datacheck.py": "1.281126d",
    "program/Data/pictools.py": "1.191126b",
    "program/Data/pictools_worker.py": "1.191126b",
    "program/Gallery/picgallery.py": "1.011126",
    "program/Data/trim.py": "1.281126d",
    "program/Data/housekeeping.py": "1.011126",
    "program/Gallery/completed.py": "1.131126b",
    "program/Gallery/model_guide.py": "1.261126b",
    "program/Gallery/trainingcard.py": "1.271126b",
    "program/Gallery/insights.py": "1.301126",
    "program/UI/shell.py": "1.271126b",
    "program/UI/widgets.py": "1.261126b",
    "program/UI/theme.css": "1.271126",
    "program/UI/login.py": "1.191126h",
    "program/UI/setup_page.py": "1.281126d",
    "program/UI/pg_home.py": "1.271126",
    "program/UI/pg_datasets.py": "1.281126b",
    "program/UI/ds_steps.py": "1.281126d",
    "program/UI/ds_train.py": "1.241126",
    "program/UI/ds_results.py": "1.271126c",
    "program/UI/ds_review.py": "1.271126c",
    "program/Training/sdqueue.py": "1.281126d",
    "program/Training/sdloss.py": "0",
    "program/Data/dsfiles.py": "0",
    "program/Data/dssort.py": "1.281126d",
    "program/Data/dsresize.py": "0",
    "program/Data/dscaptions.py": "1.281126d",
    "program/Data/dsworn.py": "0",
    "program/Gallery/libcards.py": "1.271126b",
    "program/Gallery/libpictures.py": "1.271126b",
    "program/Gallery/libsync.py": "1.271126b",
    "program/Training/lmexport.py": "1.271126c",
    "program/Data/fixedfeat.py": "1.281126d",
    "program/UI/pg_queue.py": "1.281126d",
    "program/UI/pg_collection.py": "1.271126b",
    "program/UI/lora_page.py": "1.271126b",
    "program/UI/pg_settings.py": "1.201126e",
    "program/UI/set_panels.py": "1.301126c",
    "program/Gallery/lorapage.py": "1.271126b",
    "program/Gallery/maint.py": "1.271126b",
    "program/Other/notify.py": "1.131126c",
    "program/Gallery/delete.py": "1.271126b",
    "program/UI/delete_dialog.py": "1.141126b",
    "program/Data/gapfill.py": "1.281126d",
    "program/UI/ds_gapfill.py": "1.281126d",
    "program/UI/ds_newface.py": "1.281126b",
    "program/Other/statusbar.py": "1.271126",
    "program/Other/home.py": "1.201126e",
    "program/Other/gpusmi.py": "1.051126b",
    "program/Training/savepoint.py": "1.011126",
    "program/Settings/shortcut.py": "1.231126",
    "program/Settings/launchopts.py": "1.131126c",
    "program/Settings/firstrun.py": "1.281126d",
    "program/Settings/setup.py": "1.011126",
    "program/Settings/updater.py": "1.131126c",
    "program/Settings/backup.py": "1.281126d",
    "selftest.py": "1.301126b",
    "program/Settings/machinecheck.py": "1.281126d",
    "program/Settings/selfupdate.py": "1.201126e",
    "program/Training/failcodes.py": "1.281126d",
    "program/Other/report.py": "1.131126c",
    "program/Other/manual.py": "1.131126c",
    "program/Settings/notice.py": "1.281126d",
    "program/Settings/venvcheck.py": "1.191126g",
    "program/Settings/features.py": "1.281126d",
    "program/Other/studio_css.py": "1.011126",
    "program/Training/Lora_Datatypes.py": "1.281126d",
    "program/Training/Training_Recommendations.py": "1.211126b",
    "program/Other/lora_studio.css": "1.281126b",
    "install.sh": "1.291126b",
    "start.sh": "1.281126d",
}
# what changed in each update, newest first (shown in Settings › Version)
CHANGES = [
    ("1.301126d", "Claude on the Mac: the Mac's certificates are found, and a problem is told in plain words instead of HTTP Error 502."),
    ("1.301126c", "On a Mac the shared LLM is Claude (your own API key) instead of Lemonade; the Mac can still share it with the home network."),
    ("1.301126b", "The shared local LLM can run on another computer: share this computer's LLM with the home network, or use the LLM of another computer (Settings › AI helpers › Where the LLM runs); Lemonade installs on Apple-silicon Macs."),
    ("1.301126", "A run stays in Results, its test pictures and Review and export even when its launch script is moved away or lost (for example by a sync program): LoRA Studio now keeps a copy of the launch script with each run's log."),
    ("1.291126b", "Lemonade (local LLM) in the app menu: starts the LLM when it is off and opens its own page in an app window; it still stops by itself when unused, also when no program runs. Use from Lemonade's own page now counts as use."),
    ("1.291126", "The LLM health check said the chosen model was not downloaded while it was: Lemonade lists names as user.Name:latest; names are now compared without that."),
    ("1.281126d", "The local LLM is now Lemonade, shared with RPGAssistant: off until a step needs it, starts by itself, stops when unused; Settings › AI helpers installs it, shows its state and log, and finds your old models."),
    ("1.281126c", "Step 4: a rough sort for big datasets (more than 300 pictures). Without Ollama it keeps the best pictures by quality and variety (about twice what Select picks, 100 for a character; you can change it) and moves the rest to _reserve; then the full sort only asks Ollama about those. Put them back undoes it."),
    ("1.281126b", "New dataset › Find a person: pick the person's face in one or more reference pictures, scan a folder and its subfolders, and the pictures with that face are suggested (slider for looser or stricter, click to change one by hand). Name the dataset and Make: the chosen pictures are copied into a new dataset and you go on with step 2. The face models (InsightFace buffalo_l, non-commercial use) are downloaded the first time; it runs on the processor. Needs the new package onnxruntime: start.sh installs it by itself."),
    ("1.281126", "The phone page (/m) works again: the clean-up of 1.271126b had removed the line that adds it. The self-test now checks that the phone page answers."),
    ("1.271126e", "Test pictures: a workflow's own model loader keeps all its settings (for example an int8 loader such as OTUNetLoaderW8A8: model type, LoRA mode, quantization …); settings it does not say get ComfyUI's defaults. Read your workflow again in Settings › Test pictures."),
    ("1.271126d", "Test pictures: when ComfyUI refuses the workflow, its reason is shown (for example a model file that is not in its list), not only HTTP Error 400."),
    ("1.271126c", "Test pictures: what happens is now shown. Results and Review and export show while they are being made, when LoRA Studio waits for ComfyUI, and the reason when they could not be made (before, a failure showed nothing). Review and export also opens a run whose first test pictures are still being made."),
    ("1.271126b", "Clean-up stage 4: the three biggest program files (the Collection, the training engine and the dataset steps) are split by topic into smaller files, and every part now calls the file a function lives in, without go-betweens. Nothing you use changes."),
    ("1.271126", "Review and export: after the test pictures, pick the save point by its pictures and export it to LoRA Manager (file without the epoch in the name, data, preview, the row of test pictures as example pictures, Completed, checked). Fixed features in step 2: what must stay right, in your own words, taken out of the captions as part of the trigger; step 8 lists captions that still name one."),
    ("1.261126b", "New dataset: a folder with only pictures that you put in the dataset folder becomes a dataset when you open it (10_<name>/ with the pictures and captions, _originals/, model/, log/), and the New dataset form is empty again after making one (an old 'folder somewhere else' no longer sticks). Cleanup: dead code removed (Gradio leftovers, the old caption writer, unused constants and imports), script options read and written by one set of helpers (Compare settings and profiles included), one model-file header reader. Measured at 80 datasets and 200 LoRAs: every page opens in under 0.3 s."),
    ("1.261126", "Anima: a wrong VAE is caught. The 64-channel qwen_image_2.1_vae is no longer taken for the Qwen-Image VAE (Settings › Model files marks it as not fitting), and an Anima run with any other VAE than qwen_image_vae is stopped before it starts, with a plain message, instead of failing after loading the model."),
    ("1.241126b", "Manual brought up to date: the top-right buttons (⏻ shut down), starting from the applications menu, the Queue's left menu, musubi stages and the model-file checks, the right VAE and text encoder per type, Z-Image Turbo strength 1.3, settings profiles with Compare settings, new Do / Don't lines and words (text encoder, flow shift, training adapter, settings profile, int8 / fp8 / GGUF); Browse renamed Pictures and Status; new Home and top-bar pictures."),
    ("1.241126", "Settings profiles in step 9: export the training settings of a launch script (learning rates, rank, optimizer, scheduler, shift, steps, epochs …) as a .toml file to share, and import someone's under a name you choose. Original (LoRA Studio's own) always stays; the profile is chosen per dataset and LoRA type. Imported values are checked one by one; model files, memory settings, paths and tokens are never in a profile."),
    ("1.231126b", "A shut-down button (⏻) at the top right of every page: asks first; while a training run or the queue is running it says so and stops the run first (the save points written so far stay), then shuts LoRA Studio down. The same in Settings › Start and network."),
    ("1.231126", "Settings › Start and network: Show LoRA Studio in the applications menu (Linux desktops), with its icon. Clicking it opens the page; when LoRA Studio is not running it is started first, quietly (no terminal; output in userdata/logs/shortcut-start.log). Stop LoRA Studio on the same card. The shortcut follows when the folder is moved."),
    ("1.221126", "The Hugging Face token is never written into a launch script any more: LoRA Studio passes it when it runs a script, a script run in a terminal reads it from the token file, and scripts that held it are cleaned at start (and when saved or run). Z-Image Turbo LoRAs: test pictures at strength 1.3, and the LoRA page's How to use it says so."),
    ("1.211126c", "musubi types (Z-Image, Qwen-Image, FLUX.2): stage 1 Check files reads the model files' headers and stops at once with a plain message for a ComfyUI int8 / fp8 file (musubi trains only on the full bf16 file) or a Qwen3-VL text encoder (Z-Image needs plain Qwen3 4B), instead of failing after caching."),
    ("1.211126b", "Z-Image: Turbo and Base grouped as Z-Image › Turbo / › Base. Turbo's first recommended set (to test): flow shift 3.0 for characters and concepts, 2.0 for styles. Test pictures for Z-Image LoRAs (also Base, tested on Turbo): Settings › Test pictures › Z-Image › Use LoRA Studio's workflow picks the Turbo model (int8 / fp8 first), Qwen3 4B and the FLUX AE from your ComfyUI; res_multistep, CFG 1, 8 steps, shift 3. Workflows with GGUF loaders and a model shift are kept."),
    ("1.211126", "Test pictures: a model file renamed or moved in ComfyUI after the workflow was read is found again (same name in another subfolder, or written differently, e.g. novaFurryAM_v30 / NovaFurryAMV30) and remembered; a file that is really gone stops with its name instead of ComfyUI's 'Value not in list'."),
    ("1.201126f", "Step 5: Your pictures made with this LoRA (every purpose). Your ComfyUI pictures made with the dataset's LoRA alone are shown; tick which ones Ollama scans (usable or not, and what each shows), then which ones are copied into the dataset (pinned always keep)."),
    ("1.201126e", "Left menu: every tab has its own menu on the left (foldable to icons). Datasets: search, filters, the datasets as tiles, and an open dataset's steps with their state plus Train, Results and LoRA. Collection: search, Pictures / Status / Insights / Maintenance, the filters and the parts of an open LoRA page. Settings: the groups with a search. Queue: counts and Start. Home: the cards and where you left off. The step bar, part bar and tab bars under the top tabs are gone. Improvements is removed completely (Datasets › Improvements, Fix the ticked datasets and its choices, the Only with warnings filter, and its lines in Home's Needs a look)."),
    ("1.201126d", "Illustrious, NoobAI and Pony characters train the text encoders at 5e-5 again (no --network_train_unet_only; your tests showed a major difference) and no longer get --clip_skip 2 (it does nothing for these LoRAs). Batch 1 and about 16 epochs stay."),
    ("1.201126c", "Compare settings: train one dataset several times from your standard launch script with one setting changed per run (learning rate, rank, text encoders; the save points for steps), get the same 6 test pictures of every run through ComfyUI after the queue, rate them blind (Results › Compare settings, or on the phone), and see per LoRA type which settings win (Collection › Insights), with a tick to make a clear winner the default for new launch scripts."),
    ("1.201126b", "Illustrious, NoobAI and Pony characters get your tested launch script as the default: batch 1, clip skip 2, about 16 epochs (the repeats are chosen for it), --network_train_unet_only with --text_encoder_lr 5e-5, plus 32/32, AdamW8bit 1e-4, cosine with restarts, min SNR 5, noise offset 0.0357, save and sample every epoch. --clip_skip is no longer taken out of SDXL-based scripts."),
    ("1.201126", "Illustrious, NoobAI and Pony characters use your tested setup: batch size 2 (with AdamW8bit, UNet 1e-4, text encoders 5e-5, cosine with restarts, min SNR 5, noise offset 0.0357, 32/32, save and sample every epoch, as before). Text encoders are trained again for photo datasets too (the freeze of 1.191126f is removed)."),
    ("1.191126i", "Speed test you can follow: the card shows which variant runs and what it changes, what it does right now (preparing, loading the model, caching, compiling, warming up, measuring), step and seconds per step, how long the type still takes, how busy the GPU is and its video memory, the trainer's last line and (opened) its last 40 lines. The status strip and the phone page show a running speed test too, and Stop on the phone stops it."),
    ("1.191126h", "Phone page: open http://<this computer>:<port>/m on your phone (same Wi-Fi, same login) to see what is training, how far it is and the time left, a failure with its error, the newest sample picture and the queue, with Stop now, Stop after this run and Start the queue. Small on purpose: about 1 KB every 10 s while training, once a minute otherwise, nothing while the screen is off. Settings › Start and network shows the address. Pictures and files are now only shown to a logged-in browser."),
    ("1.191126g", "Moving training to another ROCm: Settings › Updates › Show the PyTorch builds lists every stable PyTorch build on AMD's server (each made for one ROCm version) and installs the one you choose, with a GPU test, automatic undo and Go back. When the system's ROCm is newer than the one training uses, the Health check and Home say so (Keep ROCm … for training hides it). A new install takes the newest build (install.sh --torch picks one, --tested-torch the tested one); running install.sh again keeps the installed PyTorch. Progress lines stop when you leave a step during a job."),
    ("1.191126f", "The look of the result, part 2: when the pictures are photos and the result should be the model's own style (Illustrious, NoobAI, Pony, Anima), the text encoders are no longer trained, so the photo look does not stick to the trigger word. The LoRA page says under How to use it what the LoRA was made from and which words go in the prompt or the negative prompt. Step 9's Use the chosen look updates scripts saved before."),
    ("1.191126e", "The look of the result (step 7 and 9): Ollama tells per picture whether it is a photo, a drawing, a 3D render or a painting, and training adds words for that kind behind every caption (Pony photos no longer get source_anime), so a LoRA made from photos no longer ties the photo look to its trigger word. Per LoRA type you choose what the result should look like (its own style, Photo, 3D; Pony: Anime, Western cartoon, Photo), with a default per type; the test and sample pictures follow it. Check picture kinds for datasets sorted before."),
    ("1.191126d", "Find on this computer: a model file whose name does not say whether it is SDXL, Illustrious, Pony or NoobAI is now recognised by the label inside it (title, v-prediction), when it has one."),
    ("1.191126c", "Find on this computer (Settings, and the setup page): searches the folders you name for the trainers, ComfyUI, your LoRAs, datasets and model files, and suggests what to use; nothing changes until you tick and press Use."),
    ("1.191126b", "Worn items: the sort looks for the item (sets aside pictures without it), Select adds a close-up where it is small, and Weight per kind (step 7) gives each kind its own repeat folder in the launch script."),
    ("1.191126", "Settings › Updates: Go back to the PyTorch from before the last upgrade, in one click (GPU test, the versions of now kept so it can be undone)."),
    ("1.181126c", "The Collection takes in LoRA Manager changes by itself when it opens (at most once a minute): a preview you set in LoRA Manager becomes the LoRA's main picture on its tile and page."),
    ("1.181126b", "A LoRA's page takes in LoRA Manager changes when it opens (a new preview, also an older picture you picked, notes, example pictures); changed pictures get new links, so the browser no longer shows the old one."),
    ("1.181126", "NoobAI test pictures: LoRA Studio's NoobAI workflow is used when NoobAI has none of its own (no longer the SDXL one), and the checkpoint is found under the name ComfyUI knows it by (with its subfolder)."),
    ("1.171126f", "Settings › Model files: picking a file works again (the picker held the file's label together with its path, so Save and Apply failed)."),
    ("1.171126e", "Settings › Model files: reading the model folders and file headers no longer freezes the page, so the LoRA type list answers at once."),
    ("1.171126d", "Test pictures: SDXL, Illustrious and Pony have their own ComfyUI workflows too (until set, they use your SDXL one); Use LoRA Studio's workflow sets each up with its model card's advice (quality words, negative prompt, sampler, CFG, steps, CLIP skip)."),
    ("1.171126c", "Updates also install the NoobAI workflows (the Training/workflows folder is copied as a whole)."),
    ("1.171126b", "NoobAI-XL test pictures: own workflows for EPS and V-pred with NoobAI's prompt words, negative prompt, sampler, CFG and size (Use LoRA Studio's NoobAI workflow); V-pred test pictures always use v-prediction; NoobAI's negative prompt and 832x1216 in sample prompts."),
    ("1.171126", "NoobAI-XL is its own LoRA type: EPS (like Illustrious) and V-pred (--v_parameterization --zero_terminal_snr, no noise offset, Euler samples), with NoobAI's quality words; its own ComfyUI workflow slot for V-pred."),
    ("1.161126", "Step 1 is back in a dataset's step list: it shows the folders and makes model/, log/ and _originals/ when they are missing."),
    ("1.151126j", "Faster Ollama scans: the sort and the detailed scan ask one question per picture, three pictures at once."),
    ("1.151126i", "Improvements: the outfit / place note only when the captions do not name it; Show the pictures under each note; Fix looks through your own LoRA pictures for the gaps (waiting for your pick in step 5)."),
    ("1.151126h", "The caption consistency check is removed (step 7 and Automatic improvement)."),
    ("1.151126g", "Fill the gaps looks through your own ComfyUI pictures made with the dataset's LoRA alone first (Ollama says what each shows) and makes only what is still missing; a warning when more than a quarter of the dataset is LoRA-made."),
    ("1.151126f", "Step 6 removes watermarks with your own ComfyUI inpaint workflow (Settings › Test pictures (ComfyUI) › Inpaint workflow): Remove and Paint over it yourself use it while ComfyUI runs, else the picture tools."),
    ("1.151126e", "Step 6 finds more watermarks: a watermark and logo detector (OWLv2) in the picture tools, and frames, black or white bars and app bars at the edges, which the recommended crop cuts off."),
    ("1.151126d", "Improvements judge only the pictures in the repeat folder (what trains): framing, balance, alike pictures and the detailed scan's gaps were counted over every picture the sort had seen, including those Select had moved to _reserve. Pictures in _reserve are now only named as where to find what is missing; pictures added after the sort are listed as not checked. Fill the gaps (step 5) counts the repeat folder too."),
    ("1.151126c", "While the test pictures of a finished run are made, before the next run starts, the Queue page shows a card with what is made and a progress bar, and the top bar says so on every page, so the queue no longer looks stopped."),
    ("1.151126b", "Test pictures are made right after each run, before the next one in the queue starts (the save point to try first and the final file); then ComfyUI's memory is freed and the LoRA card gets the first test picture as its preview. Results opens a run with what was made: one row of test pictures per save point and Keep this one, which makes that save point the run's final file and moves the other save points to the Trash."),
    ("1.151126", "Step 4 Sort no longer stops with 'bad typecode': the look-alike check read the picture tools' results in a way that needs Python 3.13; it now works on the 3.12 LoRA Studio uses."),
    ("1.141126b", "Collection: Delete… (Browse › Select, and the LoRA page) moves a LoRA's versions, its LoRA Manager files, save points, runs, test pictures, launch scripts and, if you tick it, its dataset to the Trash. Step 5: after a detailed scan, Fill the gaps with your LoRA makes the missing kinds of pictures (close-ups, back views, other places …) with the dataset's own LoRA through ComfyUI; you pick the good ones. Too many of one framing can be set aside."),
    ("1.141126", "Going from Sort to Select no longer drops the connection: step 5 builds its picture list in the background and no longer reads the whole dataset once per picture. Step 6 opens at once (picture sizes are read from the file header instead of decoding every picture). The picture tools work with transformers 5 (the AttributeError in step 4's quick pass)."),
    ("1.131126c", "Beta: LoRA Studio on NiceGUI. The same pages, much faster; after training, Home's Just trained card leads straight to the test pictures (one LoRA: its best save point and the final file; a queue: the final file of each). The ? button opens the manual with pictures. Add pictures from a folder works again."),
    ("1.131126b", "One page per dataset: an open dataset has four parts in a bar under its name: Prepare (steps 1-8, it reopens at the step you were at), Train (the launch script, plus this dataset's queue items and last runs), Results (its runs, moved here from Training › Results; 'Runs of' still shows other datasets or all) and LoRA (its LoRA files with versions, status, best and Completed, and a button to the LoRA page). The Training tab is now the Queue tab; Insights moved to the Collection. A Collection tile opens the dataset page's LoRA part (a type label on the tile still opens that LoRA page). The status strip and Home's Last results open the run in its dataset's Results. The old Training › Results start-up load and its wiring are removed. Manual updated."),
    ("1.131126", "Redesign 4: Home is the new start page: what is training now, what needs a look (setup problems, datasets that could be better, warnings in your LoRA files), the last five results and the datasets you worked on last, each a click away. The Manual left the tab row: the ? button at the top opens it at the chapter of the page you are on, and ← Back returns there. If Collection was your start page, Home takes its place (Settings › Start and network changes it)."),
    ("1.111126j", "Redesign 3: Datasets is one list with + New dataset on top (New dataset and Edit existing are no longer two pages). Improvements has its own choices folded on the page (What Fix does; they left Settings) and Check the next fixed dataset, which opens each fixed dataset at step 5 to look it over. Training › Run's Mark as run is now Mark Completed, the one done mark. Settings is grouped like the work: Start, Datasets, Training, Results, Collection, Care."),
    ("1.111126i", "Redesign 2 (from dataset to training in one go): step 9's last button is now Save and add to the queue; with Start the queue when nothing is training ticked (remembered) the run starts at once. When a run ends, clicking the status strip opens that run in Training › Results. Results has Your rating next to the best-version mark, and Insights moved to Training as its third page (Training › Insights). Every click inside the Results lists is one event instead of four or five."),
    ("1.111126h", "Redesign 1 (Datasets steps in a natural order): Setup is now step 2 and the usable scan step 3, so the scan knows which sizes your LoRA types need. Setup shows whether the model files of the ticked types are on this computer, whether their trainer is installed and whether Ollama has a model that reads pictures; missing model files download in the background while you go on (step 9's download button does the same). Steps renamed: 6 Watermarks and size, 7 Captions, 9 Train. The manual's character description example no longer suggests body traits."),
    ("1.111126g", "Clean-up 4 (Collection and start): the old stand-alone lora_library.py program is gone (LoRA Studio is the only way in), and leftover code that nothing used any more is removed. Nothing you use changes. This ends the clean-up run: four releases, about 900 lines less, and a quicker page."),
    ("1.111126f", "Clean-up 3 (Datasets): moving between steps and opening a dataset is much quicker. A new step was four events and opening a dataset about eight more; each is now one (on the 80-dataset test copy most step changes went from 4.5-9 s of a busy browser to 1.5-2.7 s). A hidden 'Prepare' page that recalculated after every change is gone, with its unused picture check code. The example text in the character description no longer suggests body traits."),
    ("1.111126e", "Clean-up 2 (Training): the old stand-alone sdgui.py program is gone (LoRA Studio is the only way in; it had no Run page any more), with its own header, GPU display, timers and the hidden 'Run all steps' preparation, which also ran three extra steps every time you picked a LoRA type in step 9. Leftovers of the old queue table removed. Training › Results no longer searches all dataset folders for every old log without a script line on each refresh. Nothing you use changes."),
    ("1.111126d", "Clean-up 1 (status strip, timer, start-up, Settings): the page is quicker to open. Fields that the start-up already filled no longer each send their own event afterwards (the model file fields made four, the Collection's base-model filter, the caption example and the speed test list one each), the shared timer no longer redraws parts that have nothing new, and the training venv status loads with the other start-up parts. On a test copy with 80 datasets and 200 LoRAs the browser was busy about 9 s instead of 22 s while opening the page. Leftovers removed. LS_LOAD_DEBUG=1 prints how long each start-up part takes."),
    ("1.111126c", "Runs stopped before their final LoRA count as not run: listed as stopped, ticked by 'Tick the ones not run', and can be queued again."),
    ("1.111126b", "New: Settings › Speed test. Tick the LoRA types to test (quick, full, or only how fast they train now); each trains a few steps on an invented test dataset with different speed settings. Results stay per type, and 'Use the faster settings' makes new launch scripts of that type use the fastest one. Fixed: live parts with one output (for example download progress) could show 'Error' since 1.101126c."),
    ("1.111126", "New: a training speed test for the terminal (program/Training/speedtest.py). It tries faster settings on one of your own launch scripts (block swapping, pinned memory, checkpointing, attention, fp8, torch.compile, ROCm settings), measures seconds per step and video memory, and writes a report with what to change."),
    ("1.101126d", "Z-Image, Qwen-Image and FLUX.2 (musubi-tuner): a dataset with a second caption set trained on no pictures at all (musubi did not recognise IMG.sentences.txt). The pictures are now linked into musubi's cache with the right captions, and a missing caption set stops the run with a clear message."),
    ("1.101126c", "Speed: much less work for the browser. The start-up loaders run as one event, the status strip and the queue refresh without Gradio events, the shared timer sleeps while nothing runs and redraws only what changed, and launch scripts are no longer re-read on every list redraw. Typing and clicks no longer stutter, and switching tabs is near instant."),
    ("1.101126b", "Detailed scan: a face crop and a detail crop that show nearly the same (a wreath on the head) become one new picture instead of two near-duplicates."),
    ("1.101126", "Detailed scan for character datasets (step 4): finds gaps in angles, poses, expressions, outfits, places and light, and suggests per picture what to add, upscale, sharpen or crop into a new picture (step 5, only when ticked). Upscaling and sharpening use your own ComfyUI workflow, for example SeedVR2 (Settings › Test pictures), with the size and noise set per picture."),
    ("1.091126b", "Caption sets: Anima, FLUX and Chroma can use tags, sentences or both (step 3); with both, step 9 picks the set a launch script trains on. Fixed: a second LoRA type in a dataset trained on the first caption set instead of its own."),
    ("1.091126", "Character settings revised: SDXL, Illustrious and Pony train the text encoders lightly (5e-5); FLUX and Chroma use rank 32 / alpha 32 and up to 3000 steps; Z-Image Turbo up to 3000 steps; new LoRA type Z-Image Base (no training adapter); a class word in step 3 makes sentence captions begin 'trigger, a class word, ...'."),
    ("1.081126", "Datasets: the error 'desc_load didn't return enough output values' in the terminal when moving between pages is gone."),
    ("1.071126c", "SDXL, Illustrious and Pony character LoRAs now train with alpha = dim (32/32) instead of 32/16, which learned at half strength."),
    ("1.071126b", "Launch scripts: sampling is never written or run without a prompts file (sd-scripts stopped at the first sample), and SDXL, Illustrious and Pony scripts no longer get --clip_skip. A script that has them is fixed when it runs."),
    ("1.071126", "Quality words: Pony LoRA types train with score_9, score_8_up, score_7_up, source_anime in front of every caption and Illustrious with masterpiece, best quality behind it (--caption_prefix / --caption_suffix in the launch script; the caption files stay as they are; for Pony --keep_tokens also keeps the quality words and the trigger word in front); newly generated sample prompts get them too."),
    ("1.051126b", "AMD GPU values from amd-smi: ROCm 10 and newer have no rocm-smi, so the top bar, the machine check, the GPU name for the run log and Detect GPU read amd-smi (metric and static, in JSON) there, and rocm-smi on older ROCm. install.sh looks for both, tells which one it uses (and how to install amd-smi when it is missing) and saves the choice."),
    ("1.051126", "Install: the installer asks for the install folder (Enter = ~/LoraStudio; --dir still works; run inside an install it updates that one), and a moved or renamed LoRA Studio folder starts again: start.sh puts the paths of its Python environment and settings right by itself (a training environment is never thrown away). Datasets › 7: when the WD tagger writes no captions, its last lines are shown instead of a done message."),
    ("1.031126", "Worn items: a new purpose for clothes, equipment and jewelry worn by people (step 3 asks which). Step 7 writes every tag; Kinds and where they are worn keeps the kind and place words the same in every caption (other words become the name, the name is added where a tag mentions it, trigger, kinds and places first) and counts the pictures per kind (step 5 shows it too); Item tags → trigger words moves the item's own look out of the captions into the Item description next to the trigger word, keeping the kind. Sentence captions describe the person in full and only name the kind and where it is worn. Manual and reference updated."),
    ("1.011126", "The first public release of LoRA Studio. Datasets: nine steps from a folder of pictures to a launch script (usable scan, sort with pins and a usefulness check, selection, resize, WD tags or Ollama sentences with the character tags moved to the trigger words, review, launch script). Training: a queue that frees video memory between models, the live run, and Results with save points to try, test pictures through ComfyUI and comparisons. Collection: your LoRAs with training cards, LoRA Manager sync both ways, example pictures, ratings and Insights. Settings: health check, folders, Hugging Face downloads, backups, updates from a zip or from GitHub releases. Install with its own Python 3.12 on Linux, Windows (WSL2) and macOS (without training). GPL-3.0-only."),
]
HERE = Path(__file__).resolve().parent

# every file that belongs to the program (the same list as APP_FILES in install.sh, without the data files)
PARTS = [
    ("lora_studio.py", "the program: starts everything"),
    ("version.py", "this list"),
    ("program/lspaths.py", "where everything lives: program/, userdata/; moves an old install into this layout"),
    ("program/Training/sdgui.py", "the trainer side: runs, queue, history"),
    ("program/Training/sd_script.py", "launch scripts: plans, explanations, the step 9 page"),
    ("program/Data/sd_prepare.py", "preparing a dataset: captions, picture check, watermarks"),
    ("program/Training/sd_settings.py", "trainer settings: token, model files, repeat folders, subtypes, GPU"),
    ("program/Data/datasets_ui.py", "Datasets: the nine steps"),
    ("program/Data/dsflow.py", "Datasets: the logic behind the steps"),
    ("program/Data/facefind.py", "New dataset › Find a person: faces found and compared (InsightFace models, onnxruntime)"),
    ("program/Training/training_ui.py", "Training: run, queue, results"),
    ("program/Settings/settings_ui.py", "Settings"),
    ("program/Gallery/lora_library.py", "Collection (the LoRA library)"),
    ("program/Training/comfytest.py", "test pictures with ComfyUI"),
    ("program/Training/speedtest.py", "training speed test for a launch script (terminal)"),
    ("program/Training/speedjobs.py", "speed tests per LoRA type (Settings › Speed test)"),
    ("program/Training/comfyupscale.py", "upscale and sharpen pictures with your ComfyUI workflow"),
    ("program/Training/comfyinpaint.py", "remove watermarks with your ComfyUI inpaint workflow"),
    ("program/Settings/scanner.py", "Find on this computer: search folders for trainers, LoRAs, datasets, model files"),
    ("program/Data/lean.py", "The look of the result: the kind of the pictures and the style words per LoRA type"),
    ("program/Other/mobile.py", "The phone page's data: run, progress, failure, queue, newest sample picture"),
    ("program/UI/mobile_page.py", "The phone page /m: small HTML page and its routes"),
    ("program/UI/sidemenu.py", "The left menu: one foldable drawer whose contents follow the top tab"),
    ("program/Training/profiles.py", "Settings profiles: export / import training settings per LoRA type (step 9)"),
    ("program/Training/compare.py", "Compare settings: runs with one setting changed, blind rating, best per LoRA type"),
    ("program/UI/cmp_ui.py", "Compare settings: start card, rating, best settings per type"),
    ("program/UI/scan_panel.py", "Find on this computer: the search and the suggestions"),
    ("program/Data/detailscan.py", "the detailed scan: gaps and per-picture suggestions"),
    ("program/Data/captioner.py", "captions with Ollama"),
    ("program/Data/wdtagger.py", "tags with the WD tagger (wd-eva02-large-tagger-v3) for the tag-style caption sets"),
    ("program/Settings/ghupdate.py", "updates of LoRA Studio from GitHub (the newest upload), on a button"),
    ("program/Settings/hfdownload.py", "downloads missing model files from Hugging Face on a click, with your token"),
    ("program/Settings/ollamactl.py", "the local LLM's models (load, unload, download, remove)"),
    ("program/Settings/llmlink.py", "the shared local LLM (Lemonade, also used by RPGAssistant): starts and stops it"),
    ("program/Data/datacheck.py", "picture check"),
    ("program/Data/pictools.py", "picture tools (watermark removal, upscaling)"),
    ("program/Data/pictools_worker.py", "picture tools worker (runs in the sd-scripts venv)"),
    ("program/Gallery/picgallery.py", "picture gallery"),
    ("program/Data/trim.py", "trimming pictures"),
    ("program/Data/housekeeping.py", "housekeeping"),
    ("program/Gallery/completed.py", "finished-run marks"),
    ("program/Gallery/model_guide.py", "model guide"),
    ("program/Gallery/trainingcard.py", "the training card of a LoRA: its training data in separate fields"),
    ("program/Gallery/insights.py", "Insights: the datasets behind good and weak LoRAs, what your graphics card managed"),
    ("program/UI/shell.py", "the page: the top bar, tabs, status strip and the ? manual"),
    ("program/UI/widgets.py", "small shared page parts: pictures, cards, crop and paint panels, file links"),
    ("program/UI/theme.css", "the look of the NiceGUI pages, light and dark"),
    ("program/UI/login.py", "the login page"),
    ("program/UI/setup_page.py", "the setup page and the notice shown once"),
    ("program/UI/pg_home.py", "Home"),
    ("program/UI/pg_datasets.py", "Datasets: the list and the dataset page"),
    ("program/UI/ds_steps.py", "Datasets: steps 2-8 and the LoRA part"),
    ("program/UI/ds_train.py", "Datasets: step 9 Train"),
    ("program/UI/ds_results.py", "Datasets: Results (runs, loss, save points, compare)"),
    ("program/UI/ds_review.py", "Datasets: Review and export (pick the save point by its test pictures, export to LoRA Manager)"),
    ("program/Training/sdqueue.py", "The training queue: one launch script after the other, room in video memory, restart"),
    ("program/Training/sdloss.py", "The loss of a run: read from the trainer, analysed and shown"),
    ("program/Data/dsfiles.py", "The dataset folders and files: repeat folders, pictures, captions, thumbnails"),
    ("program/Data/dssort.py", "Datasets steps 3-5: usable scan, sort, select"),
    ("program/Data/dsresize.py", "Datasets step 6: watermarks and size"),
    ("program/Data/dscaptions.py", "Datasets step 7: caption sets, writing them, tags to trigger words"),
    ("program/Data/dsworn.py", "Datasets of a worn item: kinds, places, close-ups, weight per kind"),
    ("program/Gallery/libcards.py", "Collection: the cards, tiles, tables and their CSS"),
    ("program/Gallery/libpictures.py", "Collection: your pictures made with a LoRA"),
    ("program/Gallery/libsync.py", "Collection: LoRA Manager's files (sync, leftovers)"),
    ("program/Training/lmexport.py", "Review and export: the chosen save point to LoRA Manager (file, data, preview, example pictures)"),
    ("program/Data/fixedfeat.py", "Fixed features: what must stay right, taken out of the captions as part of the trigger"),
    ("program/UI/pg_queue.py", "Queue: the launch scripts, the queue and the live run"),
    ("program/UI/pg_collection.py", "Collection: Browse, Insights, Maintenance"),
    ("program/UI/lora_page.py", "Collection: the LoRA page"),
    ("program/UI/pg_settings.py", "Settings: the list on the left"),
    ("program/UI/set_panels.py", "Settings: the panels"),
    ("program/Gallery/lorapage.py", "the LoRA page's logic (details, edits, pictures)"),
    ("program/Gallery/maint.py", "Collection › Maintenance logic (sync, leftovers, orphans)"),
    ("program/Other/notify.py", "short messages at the corner of the page"),
    ("program/Gallery/delete.py", "Collection › Delete: what belongs to a LoRA, moved to the Trash"),
    ("program/UI/delete_dialog.py", "the Delete dialog of the Collection"),
    ("program/Data/gapfill.py", "step 5: fill the gaps of a dataset with its own LoRA through ComfyUI"),
    ("program/UI/ds_gapfill.py", "step 5's card Fill the gaps with your LoRA"),
    ("program/UI/ds_newface.py", "New dataset › Find a person: the card"),
    ("program/Other/statusbar.py", "status bar"),
    ("program/Other/home.py", "Home page"),
    ("program/Other/gpusmi.py", "AMD GPU values: amd-smi (ROCm 10 and newer) or rocm-smi"),
    ("program/Training/savepoint.py", "save points"),
    ("program/Settings/shortcut.py", "Settings › Start and network: the applications-menu shortcut"),
    ("program/Settings/launchopts.py", "start options"),
    ("program/Settings/firstrun.py", "first start"),
    ("program/Settings/setup.py", "setup"),
    ("program/Settings/updater.py", "updates of the trainers"),
    ("program/Settings/backup.py", "backup"),
    ("selftest.py", "self-test of the main parts"),
    ("program/Settings/machinecheck.py", "the machine check (selftest.py --machine)"),
    ("program/Settings/selfupdate.py", "updates of LoRA Studio itself (Settings › Updates)"),
    ("program/Training/failcodes.py", "what went wrong in a failed run, in a few words"),
    ("program/Other/report.py", "Report for Claude"),
    ("program/Other/manual.py", "the manual (the ? button)"),
    ("program/Settings/notice.py", "the notice about sd-scripts / musubi-tuner (first page, once)"),
    ("program/Settings/venvcheck.py", "the training venv: PyTorch and its ROCm / CUDA parts belong together"),
    ("program/Settings/features.py", "what is installed (Ollama, sd-scripts, musubi-tuner): missing parts are greyed out"),
    ("program/Other/studio_css.py", "the look (loads lora_studio.css)"),
    ("program/Training/Lora_Datatypes.py", "LoRA types"),
    ("program/Training/Training_Recommendations.py", "tuned settings"),
    ("program/Other/lora_studio.css", "the look"),
    ("install.sh", "installer"),
    ("start.sh", "start script"),
]

_PY = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']', re.M)
_TXT = re.compile(r"LoRA Studio version\s+([0-9][0-9A-Za-z.]*)")


def version_of(name: str, folder: Path | None = None) -> str | None:
    """The version written in a part, None when the file is missing, "" when it has no version."""
    p = (folder or HERE) / name
    try:
        text = p.read_text(encoding="utf-8", errors="replace")[:6000]
    except OSError:
        return None
    m = (_PY if name.endswith(".py") else _TXT).search(text)
    return m.group(1) if m else ""


def expected(name: str) -> str:
    return RELEASE.get(name, VERSION)


def parts(folder: Path | None = None) -> list[dict]:
    """[{name, what, version, want, new, state}] state: ok / old (not the version of this release) / none (no
    version) / missing; new = changed in the newest update."""
    out = []
    for name, what in PARTS:
        v = version_of(name, folder)
        want = expected(name)
        state = "missing" if v is None else "none" if v == "" else "ok" if v == want else "old"
        out.append({"name": name, "what": what, "version": v or "", "want": want, "new": want == VERSION,
                    "state": state})
    return out


def problems(folder: Path | None = None) -> list[dict]:
    return [p for p in parts(folder) if p["state"] != "ok"]


def banner() -> str:
    bad = problems()
    return f"LoRA Studio {VERSION}" + (f"  ({len(bad)} part(s) not of this release, see Settings › Version)" if bad else "")


if __name__ == "__main__":
    print(banner())
    for p in parts():
        print(f"  {p['name']:30} {p['version'] or '-':12} {p['state']}" + ("  (changed in this update)" if p["new"] else ""))
