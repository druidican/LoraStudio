# Welcome

LoRA Studio takes you from a folder of pictures to a trained LoRA, and keeps your LoRAs, their versions and the
pictures you made with them in one place. This manual shows how, with an invented example: **pip**, a small robot.
Everything you see here (pictures, runs, losses) is made-up test data.

![The whole way, from pictures to a LoRA in the Collection](img/workflow.jpg)

## The four areas

LoRA Studio has one dark look and four areas at the top; the training queue opens from the **Queue** button at the top right.

| Area | What it is for |
|---|---|
| **Home** | The start page: what you just trained (with its test pictures), what is training now, what needs a look (setup, datasets, LoRA files), the last results and the datasets you worked on last |
| **Datasets** | Your datasets (+ New dataset). Each dataset has its own page with four parts, chosen in the left menu: **Prepare** (the stages Gather, Pick and Prepare, from a folder of pictures to captions), **Train** (the launch script and its place in the queue), **Results** (its runs: what to try first, comparing versions, your rating) and **LoRA** (its LoRA files) |
| **Collection** | Your finished LoRAs: one tile per dataset (a click shows its LoRAs and versions on the right), the LoRA page with versions, pictures made with it, its training data; Maintenance (sync with LoRA Manager) |
| **Settings** | Five groups: **Health** (everything LoRA Studio needs, in one list), **Folders and start**, **Trainers and models**, **Helpers** (the local LLM, Claude, ComfyUI test pictures) and **Care** (backup, updates, version). A group shows all its parts one under the other |

## The left menu

Each area has its own menu on the left: on Home the cards of the page and where you left off; on Datasets a search,
the filters, **Sort** (last changed, name, stage, rating, number of pictures) and, for an open dataset, its steps (✓ done, ! needs a look) and its Train, Results and LoRA parts; on Collection the search, Pictures / Status / Maintenance, the
filters (with **Sort**: last trained, name, status, rating, size) and the parts of an open LoRA page; on Settings the
five groups, with a count of what needs a look. **Fold in** at the bottom folds the menu to a strip of
icons (hover one for its name; the search icon folds it out again); the browser remembers it.

**?** at the top right opens this manual at the chapter of the page you are on, with all chapters on the left; *Close* takes you back to where you were.

## The bar at the top

![The status bar](img/topbar.jpg)

It is the same on every page. The **activity pill** shows what is training now (step, loss, time left), how busy the GPU, CPU and RAM are (AMD:
from `amd-smi` with ROCm 10 and newer, `rocm-smi` before; NVIDIA: `nvidia-smi`), and
which LLM model sits in video memory (Settings › AI helpers starts and stops it). When a run ends it says so, with
the save point to try first, or what went wrong. Click the pill to see the run: what is training, or after a run its Review and export (a failed run: why it
failed). The **Queue** button next to it always opens the **training queue** on the right (the launch scripts, the
queue, the run that is training now); its number is how many runs are waiting. On a narrow window the
GPU, CPU and RAM meters are hidden.

Two buttons sit at the top right of every page:
- **?**: this manual, at the chapter of the page you are on.
- **⏻ Shut down**: stops LoRA Studio after asking. While a training run or the queue is running, it says so and stops
  the run first, like *Stop now* (the save points written so far stay). Start it again from the applications menu
  (Settings › Start and network › *Shortcut*) or with `./start.sh`.

## Starting LoRA Studio

- **From the applications menu** (Linux): tick *Show LoRA Studio in the applications menu* once in Settings › Start and
  network. The icon opens the page; when LoRA Studio is not running it starts it first, quietly, without a terminal.
- **From a terminal**: `cd ~/LoraStudio && ./start.sh`.
- **On the phone**: the phone page `/m` shows what is training (Settings › Start and network).

## Just trained

When training ends, Home's **Just trained** card shows what came out, with a direct way to its test pictures:

![Home: just trained, what is training now, where you left off, what needs a look and the last results](img/home.jpg)

- **One LoRA trained**: test pictures of its best save point (the one Results suggests trying first) and of the final
  file, side by side.
- **Several LoRAs trained** (a queue): the final file of each, together on one page.

The pictures are made right after each run, before the next one starts (Settings › Test pictures), and the LoRA card
gets one as its preview. **Review and export →** opens the run's test pictures, where you pick the save point to keep
and export it to LoRA Manager (see [Results](#results)); *Its results* opens the run in Results. *Make test
pictures* makes them when ComfyUI was not running. A click on a picture shows it large.

## Where to start

1. [First start and settings](#settings): folders, model files, the Health check.
2. [Making a dataset](#datasets): the dataset page and its steps, with what to do and what not to do in each.
3. [Training](#training) and [Results](#results): the queue, reading a failed run, picking the best version.
4. [Do and don't](#do-and-dont): the short list worth reading once.
5. [The Collection](#collection), [Updates and backups](#care) and [Installing](#install) when you need them.
