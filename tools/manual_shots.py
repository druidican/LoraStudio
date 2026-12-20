#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""Manual pictures from the demo world (pip, tools/make_test_world.py, app on port 7880 with the pretend LLM; pip set
up as an Illustrious character). Usage: python3 tools/manual_shots.py <out dir> [names…]; then save them as
program/manual/img/<name>.jpg (quality 85). Never run it against the owner's real data."""
import asyncio, sys
from playwright.async_api import async_playwright
OUT = sys.argv[1]; ONLY = set(sys.argv[2:])
URL = "http://127.0.0.1:7880/"
async def shot(pg, name, clip=None, full=False, sel=None):
    if ONLY and name not in ONLY: return
    path = f"{OUT}/{name}.png"
    if sel:
        await pg.locator(sel).first.screenshot(path=path)
    else:
        await pg.screenshot(path=path, clip=clip, full_page=full)
    print("shot", name)
async def tab(pg, name):
    await pg.get_by_role("tab", name=name).click(); await pg.wait_for_timeout(1800)
async def open_ds(pg):
    await tab(pg, "Datasets")
    await pg.locator(".ls-mi", has_text="All datasets").first.click(); await pg.wait_for_timeout(1500)
    await pg.locator(".ds-erow", has_text="pip").first.click(); await pg.wait_for_timeout(2500)
async def stage(pg, n, sub=None):
    await pg.locator(".ds-stage", has_text=n).first.click(); await pg.wait_for_timeout(2500)
    if sub:
        await pg.locator(".ds-tab", has_text=sub).first.click(); await pg.wait_for_timeout(2500)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(); pg = await b.new_page(viewport={"width":1440,"height":900})
        await pg.goto(URL); await pg.wait_for_timeout(3500)
        await shot(pg, "home")
        await shot(pg, "topbar", clip={"x":0,"y":0,"width":1440,"height":57})
        await tab(pg, "Datasets"); await shot(pg, "ds_steps")
        await pg.get_by_text("New dataset", exact=True).first.click(); await pg.wait_for_timeout(1500); await shot(pg, "ds_new")
        await open_ds(pg)
        await stage(pg, "Gather", "Setup"); await shot(pg, "step2", full=True)
        await stage(pg, "Pick", "Select")
        if not ONLY or "step5" in ONLY or "step4" in ONLY:
            await pg.get_by_role("button", name="Pick the best").click(); await pg.wait_for_timeout(12000)
        await shot(pg, "step5")
        await stage(pg, "Pick", "Scan"); await shot(pg, "step3")
        await stage(pg, "Pick", "Sort"); await shot(pg, "step4")
        await stage(pg, "Prepare", "Watermarks"); await shot(pg, "step6")
        await stage(pg, "Prepare", "Captions"); await shot(pg, "step7")
        await stage(pg, "Prepare", "Review")
        await pg.locator("#ds-grid-s8 .ds-img").first.click(); await pg.wait_for_timeout(1500)
        await shot(pg, "step8")
        await shot(pg, "step8_tags", sel="text=Tags across the dataset >> xpath=ancestor::div[contains(@class,'q-card')]")
        await stage(pg, "Train", "Train"); await shot(pg, "step9")
        await tab(pg, "Collection"); await pg.get_by_text("Rescan folders").click(); await pg.wait_for_timeout(2500)
        tiles = pg.locator(".ll-gtile")
        if await tiles.count(): await tiles.first.click(); await pg.wait_for_timeout(2000)
        await shot(pg, "collection")
        await pg.get_by_text("Maintenance", exact=True).first.click(); await pg.wait_for_timeout(1500); await shot(pg, "maint")
        await tab(pg, "Settings"); await pg.wait_for_timeout(1500); await shot(pg, "health")
        for g, name in (("Folders and start", "set_folders"), ("Trainers and models", "set_trainers"), ("Helpers", "set_ai"), ("Care", "set_version")):
            await pg.locator(".ls-mi", has_text=g).first.click(); await pg.wait_for_timeout(2500); await shot(pg, name)
        await pg.locator(".ls-act").click(); await pg.wait_for_timeout(1500); await shot(pg, "run")
        await b.close()
asyncio.run(main())
