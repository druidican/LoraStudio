# Training: the Queue

The **training queue** opens on the right when you click the **Queue** button at the top right (on every page). It lists one launch script per dataset and LoRA type, with when it last ran and how. Tick several and
*Add the ticked to the queue*, or press *Add* on one. *Start queue* trains them one after the other. (A dataset page's
Train part can put a script in the queue and start it in one go.) When a run ends, the activity pill says so; click it
to open that run's Review and export (its test pictures; a failed run opens in Results).

![The Queue: the launch scripts and the queue](img/run.jpg)

- The left menu shows how many are running, waiting, done and failed, with *Start the queue* and *Stop after this
  run* when they apply.
- The queue **stops the LLM** first, to free the video memory (it is not started again by itself).
- Each LoRA runs as its own program, so its memory is free again when it ends. Before **every** run the queue also
  asks ComfyUI (which made the test pictures of the run before) and the LLM to unload their models, and waits until
  the video memory is empty; the queue note says how much was free. A training that runs out of video memory can make
  an AMD card reset, and that takes the whole desktop with it (you are back at the login screen).
- *Stop the queue when a run fails* is on by default: a failing script does not run the next ones on a broken setup.
- *Mark Completed* hides a script you don't want to train again (a failed or never-run one); *show finished* shows the
  hidden and Completed ones again.
- A saved state shows as *Resume from epoch N*: the run goes on from there.
- *Tick the ones not run* ticks every script that has not finished: never ran, failed, or stopped before its final LoRA was written (a run stopped with Ctrl+C can end without an error, but it still counts as not run and keeps its *Add* button); *Clear finished* empties the done part of the queue,
  *Clear the queue* all of it.

## The run

While a run trains, the page shows its stages (caching, training, saving; musubi types: *Check files*, *Prepare
dataset*, *Cache latents*, *Cache text encoder*, *Train LoRA*, *Convert for ComfyUI*), the progress (step, epoch, time left),
the **loss** curve and the save points written so far, the next item in the queue, and the **Run log** (folded).
**Stop after this run** lets the running LoRA finish and then stops the queue; **Stop now** stops it at once (a
saved state, if the script writes them, lets you resume later). The top bar shows the same on every page.

After each run that ends well, its **test pictures** are made before the next run starts (Settings › Test pictures).
Meanwhile a card above the run says *🖼 Making test pictures for …: picture 3 of 8*, with a progress bar and when the
next run starts, and the top bar shows the same on every page, so the queue is not stopped, only waiting for ComfyUI.

## When a run fails

The end of a trainer log is long and hard to read. LoRA Studio reads it for you and says in a few words what went
wrong, what it means and what to do, in the queue, the top bar and on the run's page in Results.

![A failed run: what went wrong, and what to do](img/result_fail.jpg)

| What LoRA Studio says | What usually helps |
|---|---|
| **Out of video memory (OOM)** | batch size 1, a lower resolution, gradient checkpointing, close ComfyUI |
| **Out of normal memory (RAM)** | close programs, 0–1 data loader workers, cache latents to disk |
| **The loss became NaN** | sd-scripts' loss shown during training is a running average: after one bad step it stays NaN for the rest of the run, even when the training is fine. So LoRA Studio reads the loss of each step in the training log (TensorBoard, written about every 2 minutes): a few NaN steps and the run goes on and counts as fine (the log names the steps). NaN at 20 steps in a row, or at 5 steps in all: LoRA Studio **stops the run by itself** and puts everything needed to find out why into one zip in the dataset folder, `nan_reports/<run>.zip` (the run log, the launch script, the loss log, the trainer's packages and versions, the GPU and kernel messages, a list of the dataset's pictures and captions; tokens removed). With a Claude API key (Settings › AI helpers), **Claude reads that zip by itself** and writes the likely reason and the settings to change into the run log and `nan_reports/<run>.claude.md`. When the same reason comes back for one LoRA type (3 runs, or 2 datasets), **Home offers the fix**: *Use* puts it into every new plan of that type (the launch script names it in its first lines), *Undo* takes it out, *Not now* hides it |
| **A model file is missing or broken** | check Settings › Model files, download a broken file again |
| **A model file does not fit** (musubi types: Z-Image, Qwen-Image, FLUX.2) | stage 1 *Check files* names the file: a ComfyUI int8 / fp8 file (`…_int8_convrot`, `…_fp8_mixed`) cannot be trained on, use the full bf16 file; a Qwen3-VL text encoder cannot be used for Z-Image, use `qwen_3_4b.safetensors` |
| **Not started: the VAE does not fit Anima** (or *size mismatch / missing keys* while loading a VAE) | the wrong VAE for the type: Anima and Qwen-Image need `qwen_image_vae.safetensors` (a similar-looking `qwen_image_2.1_vae` is a different VAE with 64 channels; an Anima run with it is stopped before it starts, and Settings › Model files no longer suggests it); Z-Image the FLUX `ae.safetensors` |
| **Not started: the VAE does not fit FLUX.2** (or **… Z-Image**) | FLUX.2 has its own AE with 32 channels: `ae.safetensors` from black-forest-labs/FLUX.2-dev, not the FLUX.1 `ae.safetensors` (16 channels) that Z-Image uses. The two have the same file name, so keep them in separate folders; the check reads the file itself, not its name |
| **Not started: the text encoder does not fit MOSS-Image** | the W4A8 GPTQ text encoder and int8 files with input scales (some "uncensored" ones; sd-scripts stops with *Unexpected key(s) … input_scale*) work only in ComfyUI: pick `qwen3.5_9b_int8_convrot.safetensors` in Settings › Model files (*Download the missing model files* in Gather › Setup gets it) |
| **The model does not fit this LoRA type** | pick the right base model for the type |
| **No pictures to train on** | the repeat folder `<N>_<dataset name>` must hold the pictures |
| **A picture is broken** | Datasets › Pick › Scan finds it |
| **The GPU could not be used** | Settings › Version › Check this machine |
| **A program or Python package is missing** | check the venv in Settings › Trainers and GPU |
| **The trainer does not know an option** | Datasets › 9 › *Check flags against my trainer* |
| **The disk is full** | Results › *Clean up this run* frees epoch files and caches |
| **Many errors in a row** / **Python error** | press *Report for Claude* and ask about it |

**Report for Claude** (on the run's page, and in Settings › Version) makes one file with the version, the machine, the
diagnosis, the launch script and the end of the log, with your Hugging Face token and home folder removed. It is
copied too: paste it into a chat with Claude, or drop the file there.
