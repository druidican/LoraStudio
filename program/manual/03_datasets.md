# Making a dataset

**Datasets** shows **All datasets** (every dataset as a tile; the search field in the left menu and *Only not trained
yet* narrow it); **+ New dataset** is in the menu too. A folder with only pictures that you put in the dataset folder yourself shows as a tile too:
opening it makes it a dataset where it is (`10_<name>/` with the pictures and their captions moved in, `_originals/`,
`model/`, `log/`). A dataset you open gets its own page in **four stages**: the pills at the top (✓ done, ! needs a look, the open one
amber) and the left menu go between them, and the tabs under the pills between a stage's parts:

| Stage | Its parts (tabs) |
|---|---|
| **1 Gather** | *Folder* (the dataset folder, adding pictures, every part's state) and *Setup* (LoRA type, purpose, trigger word, fixed features) |
| **2 Pick** | *Select* (the picture wall with **Pick the best**, opens first), *Scan* and *Sort* (the same work by hand); the **Helpers** fold under the pictures: the detailed scan's suggestions, filling the gaps, your own pictures made with the LoRA |
| **3 Prepare** | *Watermarks and size*, *Captions* and *Review* (the checks and the tags across the dataset) |
| **4 Train & review** | *Train* (the launch script and the queue), *Review and export* (the test pictures per save point, export to LoRA Manager), *Results* (the runs) and *LoRA files* |

A stage opens at the part you most likely need next. **Pictures are renamed** to `<dataset>_001`, `<dataset>_002` …
when a dataset is made, when pictures are added, and every time a dataset is opened (pictures you dropped into the
folder yourself get their names then). Their captions, untouched copies, close-ups, pins and the sort's notes follow
the new names. It waits while a training run uses the dataset. Pictures LoRA Studio made itself keep their kind of
name (`closeup_…`, `own_…`).

The activity pill, Home's *Last results* and a click on a Collection tile open the right dataset page and part.
A dataset is one folder with one repeat folder `<N>_<name>` (for example `10_pip`): **only that folder is the
dataset**. Pictures anywhere else in the dataset folder (`_reserve/`, `_extra/`, other folders) are left out of every
count and check, so they never give false warnings.

## Gather › Folder (+ New dataset)

![Datasets › New dataset: pick a folder, name the dataset, set the repeats](img/ds_new.jpg)

Pick a folder in your dataset folder. A folder with only pictures becomes a new dataset: LoRA Studio makes the repeat
folder and moves the pictures in (*Create and continue*). Folders that already are datasets are in the dataset list.

The **dataset list** shows your datasets with their next step (Sort in the left menu); open one and it starts where
you were. The left menu shows the four stages with their state (✓ done, ! needs a look).
**Gather › Folder** shows every part in a list, and the dataset's folders (`10_name`, `_originals`, `model`, `log`). When one is missing (a
dataset made by hand, or a folder deleted), it is made as soon as you open the dataset, and the row says what was
made; a new `_originals/` then holds copies of the pictures as they are now.

![Datasets › pip: the state of each step](img/ds_steps.jpg)

### Find a person in many pictures

The second choice at the top of **New dataset**. It makes a dataset of one person out of a big pile of pictures, for
example years of photos in folders and subfolders:

1. **The person:** type the path of a reference picture and press *Load*. When there are several people in it, click
   the right face. Load two to four pictures (other angles, light, years) and the suggestion gets surer; ✕ takes a
   face out again.
2. **Where to look:** the folder to scan, with *Subfolders too*. *Scan* looks for the faces in every picture (the
   first time, the face models are downloaded, ~290 MB once). It runs on the processor: a few pictures a second;
   *Stop* keeps what was scanned so far.
3. **The suggestion:** the pictures where a face is alike enough are chosen, the others are left out, closest first.
   The number under a picture says how alike its closest face is (1 = the same picture; the same person usually
   0.45 or more, other people below 0.3); the small round picture is the face that was compared. Move the slider to
   choose more (looser) or fewer (stricter); click a picture to change it by hand (*Undo my clicks* puts them back).
   Pictures where the face is turned away, small or hidden often score low: look through the first ones that were
   left out. Adding or removing a reference face scores everything again at once, without a new scan.

Name the dataset and set the repeats on the right, then **Make the dataset**: the chosen pictures (and their
captions, if they have any) are copied into a new dataset; the scanned folder stays as it is. You go on with
**2 · Setup** as usual, and the usable scan, sort and select still judge the pictures.

The face models are InsightFace's *buffalo_l*, free for non-commercial use only. Only make a LoRA of a real person
with that person's consent.

**Add pictures from a folder** (an open dataset, above its steps): pictures that are good enough and not already in the dataset are
copied into its repeat folder (and into `_originals/`). Then sort and select again.

## What makes good training pictures

![Good pictures and the ones the checks catch](img/good_bad.jpg)

For a character: **20–40 pictures**, the same character, different framings, outfits, places and light. Fewer good
pictures beat many similar ones. For a style: 30–80 pictures in that style with different subjects.

![Framing: full body, upper body, close-up](img/framing.jpg)

## Gather › Setup

![Pick › Scan: LoRA type, purpose, trigger word](img/step3.jpg)

- **LoRA type**: the base model family. Several are fine: sorting uses the strictest size, Prepare › Captions writes one caption
  set per caption style, Train & review › Train one launch script per type.
- **Captions for Anima, FLUX and Chroma** (shown when one of them is ticked): these models read both tags and
  sentences. *Each type's usual style* gives Anima tags and FLUX / Chroma sentences; *Tags* or *Sentences* gives them
  that one; *Both* makes Prepare › Captions write a tag set **and** a sentence set, and Train & review › Train asks which one each launch script
  trains on.
- **Purpose**: character, style, object, **worn item**, action or concept. It decides how the captions are written
  and how the pictures are judged. A **worn item** is clothes, equipment or jewelry that people wear (a collection of
  rings and hair clips, a jacket, an armour); pick which of the three, so Prepare › Captions knows which tags describe the item.
  For a worn item the sort (with the picture tools) also **looks for the item** with the kind words (Prepare › Captions's kinds,
  else the usual ones for the three): a picture where it is not found is set aside (*the worn item was not found*;
  pin it 📌 to keep it), and where it covers less than 2 % of the picture, Select adds a **close-up** around it as a
  new picture (`closeup_<name>.png`, the picture itself stays; not when the item is too small to give 384 pixels a
  side).
- **Trigger word**: the first word of every caption, the word you put in a prompt to call the LoRA (`pip`).
- **Class word** (character): what the trigger word is, in one general word (`robot`, `person`, `cat`). Sentence
  captions (FLUX, Chroma, Z-Image …) then begin `pip, a robot, …`, so the text encoder knows what kind of thing the
  new word means, which helps likeness. Tag captions are not changed. Leave it empty to start with the trigger word
  alone.

**Fixed features: what must stay right** (the card under them): things that belong to the subject and must not be
misread by the taggers: an outfit, an object, a colour, a style, the gender. Write each in **your own words** (LoRA
Studio suggests none), and next to it the **wrong words** the WD tagger or the LLM use for it (`goggles, visor` for an
orange visor; *from the tags…* lists the tags in the dataset's captions to tick). Each fixed feature is **part of the
trigger**: the word and its wrong words are left out of every caption, tags and sentences, so the trigger word learns
them. Prepare › Captions takes them out when it writes the captions and tells the LLM not to name them; Prepare › Review lists captions that
still do. When the gender is a fixed feature, the class word goes too (sentence captions begin `pip, …`).

![Gather › Setup: fixed features, in your own words](img/fixed.jpg)

**Ready for these LoRA types?** (the card on the right): for each ticked type, whether its model files are on this computer and its trainer is installed, and whether the LLM has a model that reads pictures (the sort and sentence captions need it). *⬇ Download the missing model files* fetches them from Hugging Face **in the background**: go on with the next steps meanwhile; the line under the button says how far it is.

## Pick › Scan

![Gather › Setup: size, sharpness and broken files, in seconds, no AI](img/step2.jpg)

*Scan the pictures* finds pictures that are too small for the LoRA types you ticked in Setup, blurry, broken or duplicates. *Move not
usable to _reserve* moves them out (never deletes). Tick *Also look at the pictures outside the repeat folder* to let
steps 3, 4 and 5 see pictures in `_reserve/` and other folders too: the ones you keep in Pick › Select join the repeat
folder, and the setting switches itself off again when a launch script is saved.

## Pick › Sort

![Pick › Sort: the quick pass and the LLM pass](img/step4.jpg)

Pass 1 (no AI) removes what is too small, blurry or a duplicate. Pass 2 asks the LLM vision model about every
picture: one clear subject, framing, outfit, place, quality, watermarks, and how much the picture shows of the
subject. A picture that teaches almost nothing (the subject tiny, hidden or lost in the background) is left out; one
that shows a detail well (a tattoo, jewellery) ranks higher. For a character, a picture is also left out when clothes,
pose or angle hide nearly everything about the character, when the figure is small and the face tiny, or when it shows
only plain hands or feet (a tail, horns or a tattoo stay as detail shots). Sharpness only decides between pictures
that show the character equally well. Three pictures are asked at once (the LLM answers them together when it is set
up for it, see Settings › AI helpers), about a second or two per picture. Without the LLM only pass 1 runs,
and Pick › Select then picks by quality alone.

**A big dataset** (more than 300 pictures): asking the LLM about every picture takes hours, so Pick › Sort offers the
**rough sort** first. Without the LLM it keeps the best pictures and moves the rest to `_reserve/`. Best means sharp,
big enough, not a duplicate, a good quality score from the picture tools, and for a character one person in the
picture; a picture much like one already kept counts less, so the kept ones vary. Your 📌 and ⛔ pins win. *Keep*
starts at about twice what Pick › Select picks for this LoRA type and purpose (100 for a character), so Select
still has a choice. *Rough sort, then the full sort* runs both; *Rough sort only* stops after it. *Put them back*
returns the pictures the rough sort moved (only those).

![Pick › Sort: the rough sort of a big dataset](img/rough.jpg)

**Detailed scan** (characters; tick it above *Sort*, it is remembered per dataset): after the sort, LoRA Studio
looks at the dataset as a whole. Its questions (angle, pose, expression, light, where the face is and a detail worth
a close-up) are asked together with the sort's, in one look at each picture, so it adds little time; only pictures
the sort already knew from before are asked once more. It counts framings, angles, poses, expressions, outfits, places
and light over the pictures the sort keeps. What is missing or rare is a **gap** (*Angle: side (none)*). It judges how well a picture shows things (visible, sharp, big enough, from which side), never
whose face it is.

## Pick › Select

![Pick › Select: the suggested size and the mix of framings](img/step5.jpg)

**Pick for me** (on top): **Pick the best** does the whole pick in one go: a quick rough pass first when the dataset
has more than 300 pictures, then the sort (with the LLM when it is installed), and the detailed scan when it is ticked
(characters). The pictures below then show its suggestion, ticked. Nothing is moved until you press *Confirm
selection*; your pins always win. *Scan* and *Sort* in the tabs above do the same work step by step.

A suggested number of pictures for the type and purpose, and a selection: **Safe** takes the cleanest pictures first,
**Varied** more close-ups, angles, outfits and details. When you have rated LoRAs, a line says what your good LoRAs of
this type had (pictures, close-ups, full body; see [Insights](#results)). Untick what you don't want; *Confirm
selection* moves the rest to `_reserve/`; *Move all back from _reserve* undoes it.

The **Helpers** fold under the pictures holds the three helpers below. **Detailed scan** (after a detailed scan): the gaps, the counts, and the suggestions, each with a thumbnail and
the reason. **Nothing happens until you tick a suggestion and press *Do the ticked***:

- ➕ **add**: a picture the sort left out that fills a gap; it gets an 📌 Always pin.
- ⤢ **upscale**: a kept picture smaller than the LoRA type needs, enlarged to the size it trains at (1024 px, 512 for
  SD 1.5).
- ✦ **sharpen**: a kept picture that is a little soft, run through the upscaler at the same size.
- ✂ **new picture of the face / a detail**: a small face or detail in a big picture is cut out as a **new picture**
  next to the original (`b07_face1.png`), upscaled when it is small, and pinned 📌 Always. It has no caption yet:
  Prepare › Captions *Only pictures without a caption* writes it.

![Fill the gaps with your LoRA](img/step5_gaps.jpg)

**Fill the gaps with your LoRA** card (after a detailed scan): when the dataset has too few pictures of a kind (no
close-ups, no back view, one place only …), set how many of each and press **Fill the gaps**. First your own ComfyUI
pictures made with this dataset's LoRA **and no other LoRA** are looked through (the ones the LoRA page found when
scanning your picture folders; newest version and highest strength first): the LLM tells what each one shows, with the
same questions as the sort and the detailed scan, and the ones that fit a gap are offered, marked *yours* (a copy; the
original stays where it is). Up to 60 pictures are looked at per press; the answers are kept, so pressing again goes
on. What they cannot fill is then made new with the dataset's own LoRA (its newest version) through your test-picture
workflow in ComfyUI (Settings › Test pictures). Click a picture to see it large, tick the good ones and press **Add
the ticked to the dataset**: they join the repeat folder as `found_<kind>_N` / `made_<kind>_N` with an 📌 Always pin,
and the rest go to the Trash (*Throw them all away* discards them all); your own pictures offered once are not offered
again. Their captions are written in Prepare › Captions. **Too many of one kind** (more than 60 % full body, for example) is
outweighed by more of the other kinds; for a framing, *Set some aside* also gives the lowest-ranked of them the ⛔ Never
pin. The prompts only name the kind (framing, angle, pose, expression, light, outfit, place), with the trigger word and
the class word. Look at these pictures carefully: a LoRA repeats its own mistakes, so only add the ones that are
right. When more than a quarter of the repeat folder is made by the LoRA, the card warns.

Upscaling and sharpening use your **upscale workflow** in ComfyUI (Settings › Test pictures (ComfyUI)); without it,
upscales use LoRA Studio's own picture tools when they are installed, and sharpening waits. The originals, and the crops
as they were cut, stay in `_originals/`.

The sort can still be wrong. Under each picture: **📌 Always** keeps it whatever the rules say (a unique detail the
sort dropped), **⛔ Never** leaves it out (useless content the sort kept). Pins are saved at once, stay after a new
sort; click a pin again to remove it.

### Your pictures made with this LoRA

For a new version of a LoRA, the pictures you made with it can join its dataset (every purpose; open the folded
**Your pictures made with this LoRA** in Pick › Select). It lists your ComfyUI pictures made with this dataset's LoRA alone,
newest version first: a picture made together with other LoRAs is left out, because their look would be learned too.
They are found through the LoRA page's *Pictures made with it* (scan your picture folder there first).

1. Tick the pictures that look right and press **Scan the ticked**: The LLM says for each whether it is usable (✗ and
   why) and what it shows (framing, angle, pose, expression, light, outfit, place). Each picture is asked about once.
2. The usable ones stay ticked. Change the ticks and press **Add the ticked to the dataset**: they are copied into
   the repeat folder as `own_<framing>_N` with the 📌 always keep pin; your originals stay where they are. Write their
   captions in Prepare › Captions.

![Pick › Select: your pictures made with the LoRA, scanned](img/own_pics.jpg)

A few that show what the dataset lacks (a side view, another outfit) help. Many teach the LoRA its own mistakes:
when more than a quarter of the repeat folder is made by the LoRA, the card warns.

## Prepare: the checklist

Each Prepare tab starts with the **checklist**: Watermarks, Size, Captions, Tags (a tag spelled more than one way,
such as `blue_eyes` and `blue eyes`), Fixed features (captions that still name one) and Review, each with ✓ done,
! needs a look or ○ not yet, and a few words. Click an item to open the tab that deals with it.

## Prepare › Watermarks and size

![Prepare › Watermarks and size: watermarks first, then the size of each picture](img/step6.jpg)

**Watermarks** found by the sort: remove them (your ComfyUI inpaint workflow fills them in while ComfyUI runs, see
Settings › Test pictures (ComfyUI); else the picture tools), crop them off, set the picture
aside or keep it. The sort finds them three ways: a watermark detector in the picture tools (logos, signatures, site
names and text near the edges; marked *(detector)*; the first use downloads it, about 0.6 GB), the LLM question in
pass 2, and a check of the edges for **frames, black or white bars and app bars** (a status bar, a screenshot's
frame). A frame is drawn in yellow and the recommended crop cuts it off; a flat background that ends at the person is
not taken for a bar. *Recommended for the undecided* fills in the ones you have not chosen; *Apply the watermark choices*
does it. Click a picture to paint over a watermark yourself (*Remove what I painted*).

**Size, per picture**: what will happen to each picture, in the *Do* column (scale down, crop, keep). Pictures bigger
than needed are scaled down, never squared or padded. Click a picture to crop it yourself: *Around the person*
suggests a crop, *Use this crop* keeps it. *Resize* does the lot. The originals stay in `_originals/`, and *Put the
originals back* undoes the step.

## Prepare › Captions

![Prepare › Captions: captions](img/step7.jpg)

![Prepare › Captions: the kinds of the pictures and the look of the result per LoRA type](img/step7_look.jpg)

**The look of the result** (the card above the caption buttons): captions say what is *in* a picture, not what
*kind* of picture it is. A LoRA made from photos therefore ties the photo look to the trigger word, and on a drawing
model (Illustrious, NoobAI, Pony, Anima) that look fights the model: strange half-real pictures. So:

- **Kinds of pictures**: the sort (Pick › Sort) asks the LLM per picture whether it is a photo, a drawing, a 3D render or a
  painting. For datasets sorted before, **Check picture kinds** asks only that (quick); *Check them all again* asks
  for every picture. The most common kind counts; when more than 1 in 5 are of another kind, Prepare › Review says so.
- **Training adds words for that kind** behind every caption (the caption files stay as they are):
  Illustrious, NoobAI and Anima photos get `realistic, photorealistic, photo (medium)`, Pony photos `photo, realistic`
  (and no `source_anime` in front: Pony has no source word for photos), SDXL, FLUX, Z-Image and the other
  sentence models `photo` (drawings: `illustration`). The photo look then belongs to these words, not to the trigger.
- **The result should look like**, per LoRA type: *its own style* (Illustrious: manga; NoobAI and Anima: anime),
  *Photo* or *3D*; Pony: *Anime*, *Western cartoon* or *Photo*; SDXL and the sentence models: *Photo* or *Drawing*.
  The default fits the type; a realistic version of Pony or Illustrious (*real* or *photo* in the name of the model
  file in Settings) starts at *Photo*. Anima has no Photo: its model card says it does not do realism. The choice
  decides where the words go in the **test pictures** and the **sample prompts**: its own style puts them in the
  negative prompt, Photo in the prompt (Pony: `source_anime` or `source_cartoon` in the prompt). Do the same when
  you make pictures with the LoRA.

9 Train shows the same choice for its type. A launch script saved before (or with other words) gets a note there:
**Use the chosen look in this script** puts the right words in and adds the
note for the LoRA page (Save keeps it; its sample prompts stay as they are). The **LoRA page** in the Collection then
says under *How to use it* what the LoRA was made from and which words to put in the prompt or the negative prompt
(also on its Training card).

**Write the captions** writes a caption for every picture; *Only pictures without a caption* fills the gaps; *Stop*
stops. **Tags** (Illustrious, Pony, SDXL, Anima) come from the **WD tagger** (wd-eva02-large-tagger-v3, run by
sd-scripts; no LLM needed, about 1.2 GB downloaded the first time); **sentences** (Z-Image, FLUX, Qwen-Image) come
from the LLM. For a character, captions describe what **changes** (clothes, pose, place); what is always the character
belongs to the trigger word.

![Prepare › Captions for a character: every tag with its count; the ticked ones move next to the trigger word](img/step7_tags.jpg)

**Character tags → trigger words** (tags, character datasets): the WD tagger writes **every** tag, also the
character's own (hair, eyes, freckles …). The card lists all tags with the number of pictures that have them; the
character's traits in most pictures are ticked already, and you tick or untick the rest. **Move the ticked tags**
takes them out of every caption and puts them in the Character description; the captions with all tags are kept,
and **Put them back** undoes it. *Read the tags* reads the captions again after you changed them by hand.

**For a worn item** the same card is called **Item tags → trigger words**: the WD tagger writes every tag, also the
item's own look (metal, stones, pattern, material); the look words in many pictures are ticked already. A tag with a
kind in it (*gold ring*) leaves the kind (*ring*) when it moves. Above it, **Kinds and where they are worn**:

![Prepare › Captions for a worn item: the kinds, where they are worn, and the item's look moved to the trigger words](img/step7_worn.jpg)

- One line per **kind** you want to ask for in a prompt, with the other words the tagger uses after `=`:
  `hair clip = hairclip, hair ornament`. The same for **where** they are worn: `on index finger`, `in hair`.
  *Suggest from the tags* fills both from what the captions say.
- **Make the words the same** turns the other words into the kind's name in every caption, adds the name where a
  tag mentions it (*gold ring* also gets *ring*), and puts the trigger word, the kinds and the places first. It counts
  the pictures per kind and warns when a kind is in fewer than a third of them (Pick › Select shows the same count): then
  the trigger word mostly means the others, so add pictures of it or turn on **Weight per kind**.
- **Weight per kind**: with it on, the launch script gives each kind its own repeat folder, so a kind with few
  pictures is trained more often (its weight × the repeats) and every kind counts about the same. Each picture counts
  for the rarest kind its caption names; pictures that name no kind keep weight 1. The weights are worked out from the
  captions (at most 5) and can be changed; *Save the weights*, then make the launch script again in Train & review › Train. Nothing is
  moved: the script links the pictures into `.lsflow/kinds_view/` at every run (the folders are listed at the start
  of the run), and the plan line says how many pictures the dataset counts as.
- The person in the pictures is described in full (hair, face, the other clothes, pose, place), so the LoRA learns
  only the item. In ComfyUI you then write `lsjc, ring, on ring finger, …`.

**Character description**: the traits the trigger word learns, in words (*round glasses, red scarf, silver earrings*).
They are put next to the trigger word in the LoRA's LoRA Manager data, so ComfyUI offers them with it and you can add
them to a prompt to make the character stronger. *Suggest from the tags* fills in what the WD tagger saw in most
pictures; add what is missing, then *Save*.

**Caption settings** (the folded section): the length and detail of the captions, the **Never describe** list (what
sentence captions leave out for a character), and **Try on 3 pictures** to see the result first. *Undo last change*
puts the captions from before the last run back.

## Prepare › Review

![Prepare › Review: the folder, the checks and every picture with its caption](img/step8.jpg)

![Prepare › Review: every tag of the dataset with its count](img/step8_tags.jpg)

The last look, in three columns: on the left the folder and the checks (pictures without a caption, captions
without the trigger word first, very long captions); in the middle the picture you clicked with its caption(s) to
edit (*Save*) above all the pictures (*Problems first* or *All*); on the right the **tags across the dataset**.

**Fixed features** (on top, when the dataset has them): captions that still name a fixed feature or one of its wrong
words, for example written by hand or by an older caption run. *Take out* (one picture) or *Take them out everywhere*
removes them (in sentences, the part of the sentence that names it); the Captions tab's *Undo last change* brings them back.

**Tags across the dataset** (on the right, when the dataset has tag captions): every tag of the tag captions
(IMG.txt, or IMG.tags.txt next to sentence captions) in alphabetical order, with the number of captions it is in. Each
spelling is its own row, so `blue_eyes` next to `blue eyes` shows at once (and a line under the list names them).
Click a tag to pick it, or search the list.

- **Delete** takes the tag (or several, separated by commas) out of every caption.
- **Rename** gives it the new name in every caption; a caption that already has the new name keeps it once.
- **Add to every caption** puts one or more tags *after the trigger word* or *at the end*, in every caption that does
  not have them yet.
- **Undo** takes the changes back one at a time, newest first (the button says which).

The trigger word is never changed, and the sentence captions are not touched.

## Train & review › Train

![Train & review › Train: the plan, the settings and their recommendations](img/step9.jpg)

The recommended settings for the type, purpose and number of pictures, each with your value, the recommendation and
what it means. Change a field and the plan (steps, time) follows; *Use recommended* puts a value back, *Set epochs to
hit the target steps* adjusts the epochs. **More settings** has the optimizer, scheduler, saving, model files, the
advanced values and the repeat folder; **Why these settings** has the notes and the checks before training; **The
script text** shows the script itself.

- **Settings profile**: the training settings of a LoRA type, to share and to try. *Original (LoRA Studio)* is
  LoRA Studio's own settings and is always there. **Export…** writes the settings of the open launch script for this
  purpose (learning rates, rank and alpha, optimizer, scheduler, warm-up, flow shift, timestep sampling, noise offset,
  min SNR, target steps, epochs) into a `.toml` file, with a name, your name and a note; model files, memory settings
  (block swap, fp8, batch size), paths and your token are never in it. It is also kept here as a profile of yours.
  **Import…** reads such a file for this LoRA type and keeps it under the name you choose; every value is checked
  (a known setting, a number in its range, a plain name), and what is skipped is listed. Pick a profile in the list:
  a new launch script is made with it (it is written into the script as `# lorastudio-profile:`), a saved script gets
  its values written into the text (*Save* keeps them). The choice is kept per dataset and type, so it is your own
  choice, not a setting for every dataset. A profile wins over *Compare settings*. **Delete profile** removes an
  imported one; datasets that used it go back to Original.

  ![Train & review › Train: an imported settings profile](img/train_profile.jpg)

- **Missing model files**: when a model file the script needs is missing, a card offers *⬇ Download from Hugging Face*
  for it (with your token for gated models). It downloads in the background, the same way as in Gather › Setup; when it is
  done, *Use model files from Settings* puts the files into a script that is already open.
- **From your own runs** (after a few rated LoRAs, see [Insights](#results)): *Your graphics card* warns when this
  batch size ran out of video memory before and estimates the time from your runs; *Your good LoRAs* shows their
  settings next to the recommendations; *Epochs* suggests fewer when your runs usually peaked early.

**Quality words**: a **Pony** LoRA type (a subtype with Pony in its name) trains with `score_9, score_8_up,
score_7_up` and the source word of your choice in front of every caption (not for photos: see *The look of the
result* in Prepare › Captions), an **Illustrious** one with `masterpiece, best quality` behind
it, a **NoobAI-XL** one (EPS or V-pred) with `masterpiece, best quality, newest, absurdres, highres` in front of it.
The launch script adds them while training (`--caption_prefix` / `--caption_suffix`, the caption files stay as
they are; for Pony and NoobAI `--keep_tokens` keeps them and the trigger word in front), and new sample prompts get them too
(an existing prompts file is kept as you wrote it).

**NoobAI-XL** comes as two LoRA types. **NoobAI-XL EPS** is a normal SDXL model and trains like Illustrious.
**NoobAI-XL V-pred** is a v-prediction model: its launch scripts get `--v_parameterization --zero_terminal_snr`
(without them the LoRA learns the wrong thing), no `--noise_offset` (zero terminal SNR already covers very dark and
very bright pictures) and the Euler sampler for the sample pictures. Use each only with its own checkpoint
(Settings › Training › model files). Both get NoobAI's negative prompt and picture size (832×1216, 28 steps, CFG 5.5 / 5) in
their sample prompts. Their test pictures have their own workflows in Settings › Test pictures.

**Character defaults per model** (since 1.091126; *Why these settings* explains each):

| LoRA type | Rank / alpha | Learning rate | Steps | Also |
|---|---|---|---|---|
| SDXL | 32 / 32 | 1e-4, text encoders 5e-5 | 1600–3000 | the text encoders learn the trigger word too; batch at most 4 |
| Illustrious, Pony, NoobAI-XL | 32 / 32 | 1e-4, text encoders 5e-5 | 1600–3000 | the tested setup: batch 1, about 16 epochs; training the text encoders makes a large difference |
| Anima | 16 / 16 | 1e-4 | 1200–2200 | |
| FLUX.1, Chroma | 32 / 32 | 1e-4 | 1600–3000 | without `--fp8_base` and with block swapping if results stay blurry |
| Z-Image › Turbo | 32 / 32 | 1e-4 | 1600–3000 | with the training adapter; flow shift 3.0 (styles 2.0); a first set to try, not yet tested |
| Z-Image › Base | 32 / 32 | 1e-4 | 1600–3000 | no adapter; the LoRA also works on Turbo (strength 1.0–1.5) |
| MOSS-Image | 32 / 32 | 1e-4 | 1400–2800 | text encoder frozen; a first set to try, not yet tested |

Alpha is always the same as the rank: a lower alpha makes the LoRA learn at a fraction of its strength.

**Z-Image** has two LoRA types, *Z-Image › Turbo* and *Z-Image › Base*, both trained with musubi-tuner. Training
needs the full files (musubi cannot read int8 or GGUF): `z_image_turbo_bf16.safetensors` (Base:
`z_image_bf16.safetensors`), `qwen_3_4b.safetensors`, `ae.safetensors` and, for Turbo, the training adapter
`zimage_turbo_training_adapter_v2.safetensors`. Stage 1 *Check files* stops at once when one does not fit: a ComfyUI int8 / fp8 file (`…_int8_convrot`, `…_fp8_mixed`) or a Qwen3-VL text encoder. For pictures in ComfyUI a smaller set does the same in half the
memory: `z_image_turbo_int8_convrot.safetensors` (Comfy-Org/z_image_turbo) or `z-image-turbo-Q6_K.gguf`
(jayn7/Z-Image-Turbo-GGUF, with ComfyUI-GGUF), `qwen_3_4b_fp8_mixed.safetensors` and the same `ae.safetensors`. A
Z-Image LoRA's test pictures are made on Turbo (8 steps, CFG 1, shift 3; Settings › Test pictures), also for a Base
LoRA.

**MOSS-Image** (OpenMOSS, a 5B model that reads sentences through Qwen3.5 9B) trains with sd-scripts'
`moss_image_train_network.py` (sd-scripts from late November 2026; update it in Settings › Updates). It needs three
files: the model (`moss_image_base_int8_convrot.safetensors`, or the SFT one, or a bf16 file), the text encoder
`qwen3.5_9b_int8_convrot.safetensors` and the FLUX.2 VAE (`flux2-vae_small.safetensors`); *Download the missing model
files* gets them from Comfy-Org/MOSS-Image. Unlike the musubi types, sd-scripts trains on ComfyUI's int8 files as they
are, which keeps a run at about 9 GB of video memory; a bf16 model file gets `--convrot_int8` added. The W4A8 GPTQ text
encoder (`qwen3.5_9b_w4a8_gptq`) is for ComfyUI only: a run with it is stopped before it starts. Train on Base when you
have it; the LoRA is then used on SFT, where its test pictures are made.

**Caption set for this launch script** (only when the dataset has a tag set and a sentence set that this LoRA type
can read): pick *Tags (IMG.txt)* or *Sentences (IMG.sentences.txt)*. It is written into the script
(`--caption_extension`) and remembered for the next version. Types that read only one style (Illustrious, Pony,
Z-Image …) always train on their own set.

**Save as new version** writes `pipILLV1.sh`, the next one `pipILLV2.sh`; older scripts move to `_old_runs/`.
**Save and add to the queue** saves the open script (or saves it as its new version when none is open) and puts it in
the queue. With *Start the queue when nothing is training* ticked (remembered), training starts at once and the status
strip at the top follows it; otherwise the training queue (the activity pill at the top) starts it. The card *This dataset in the queue*
at the bottom shows its queue items and its last runs (a click opens the run in Results).
