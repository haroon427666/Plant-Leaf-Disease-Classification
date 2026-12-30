"""Capture real screenshots of the running Streamlit application with Playwright.

Usage (with the app already running on http://localhost:8501):
    python scripts/capture_screenshots.py [--url http://localhost:8501]

Outputs (written to screenshots/):
    application.png       landing page / diagnose tab (empty state)
    prediction.png        live prediction on a held-out sample leaf
    gradcam.png           Grad-CAM overlay for the same prediction
    performance.png       model performance tab (metrics + comparison table)
    performance_charts.png  training curves and comparison chart
    dataset_model.png     dataset & model information tab
    about_links.png       about / links tab

Run this script with a Python environment that has Playwright installed
(Playwright 1.65+, Chromium 1255 or system Edge/Chrome).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots"
VIEWPORT = {"width": 1440, "height": 1320}


def wait_app_ready(page: Page, timeout: int = 120_000) -> None:
    page.wait_for_selector(".hero", timeout=timeout)
    page.wait_for_selector("section[data-testid='stSidebar']", timeout=timeout)
    # Let fonts, images and the model finish loading.
    try:
        page.wait_for_load_state("networkidle", timeout=15_000)
    except Exception:
        pass
    time.sleep(2.5)


def click_tab(page: Page, text: str) -> None:
    # Streamlit renders tabs as buttons with role="tab" (markup differs across versions).
    tab = page.get_by_role("tab", name=re.compile(re.escape(text), re.I)).first
    tab.wait_for(state="visible", timeout=15_000)
    tab.scroll_into_view_if_needed()
    tab.click()
    time.sleep(2.2)


MAIN_CONTAINER_JS = """
    const el = document.querySelector('main[data-testid="stMain"]') ||
               document.querySelector('#stMain') ||
               document.querySelector('[data-testid="stMain"]') ||
               document.querySelector('section[data-testid="stMain"]') ||
               document.querySelector('section.main');
"""


def scroll_to_top(page: Page) -> None:
    page.evaluate(
        """() => {
            window.scrollTo(0, 0);
            """ + MAIN_CONTAINER_JS + """
            if (el) el.scrollTo(0, 0);
        }"""
    )
    time.sleep(0.6)


def scroll_main(page: Page, y: int) -> None:
    page.evaluate(
        """(y) => {
            """ + MAIN_CONTAINER_JS + """
            if (el) el.scrollTo(0, y);
            else window.scrollTo(0, y);
        }""",
        y,
    )
    time.sleep(1.0)


def shot(page: Page, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    page.screenshot(path=str(path), full_page=False)
    print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--skip-empty", action="store_true", help="Skip landing screenshot if app state is already populated.")
    args = parser.parse_args()

    console_errors: list[str] = []
    with sync_playwright() as p:
        browser = None
        for launcher in (
            lambda: p.chromium.launch(headless=True, args=["--force-device-scale-factor=1"]),
            lambda: p.chromium.launch(channel="msedge", headless=True),
            lambda: p.chromium.launch(channel="chrome", headless=True),
        ):
            try:
                browser = launcher()
                break
            except Exception as exc:  # try next browser
                print("launch attempt failed:", str(exc).splitlines()[0][:140])
        if browser is None:
            raise SystemExit("Could not launch Chromium/Edge/Chrome via Playwright.")

        context = browser.new_context(viewport=VIEWPORT, device_scale_factor=2, locale="en-US")
        page = context.new_page()
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

        page.goto(args.url, wait_until="domcontentloaded", timeout=120_000)
        wait_app_ready(page)
        scroll_to_top(page)

        # 1. Landing / empty diagnose tab
        if not args.skip_empty:
            shot(page, "application.png")

        # 2. Switch to sample-leaf mode → live prediction
        try:
            sample_label = page.get_by_text("Try a sample leaf", exact=True).first
            sample_label.click()
            page.wait_for_selector(".pred-card", timeout=90_000)
            page.wait_for_selector(".bars", timeout=30_000)
            time.sleep(2.0)
            scroll_to_top(page)
            shot(page, "prediction.png")

            # 3. Grad-CAM overlay
            expander = page.get_by_text("Where did the model look? (Grad-CAM explanation)", exact=True).first
            expander.scroll_into_view_if_needed()
            expander.click()
            time.sleep(1.0)
            checkbox = page.get_by_text("Generate Grad-CAM overlay for this prediction", exact=True).first
            checkbox.scroll_into_view_if_needed()
            checkbox.click()
            time.sleep(4.0)
            # Scroll the Grad-CAM overlay caption into the centre of the viewport so the
            # two comparison images (input leaf + heatmap) are both visible in the shot.
            cam_caption = page.get_by_text("Grad-CAM overlay (red = most influential regions)", exact=False).first
            cam_caption.wait_for(state="visible", timeout=30_000)
            cam_caption.scroll_into_view_if_needed()
            time.sleep(1.0)
            shot(page, "gradcam.png")
        except Exception as exc:
            print("WARNING: prediction/Grad-CAM capture failed:", exc)

        # 4. Model performance tab
        try:
            click_tab(page, "Model Performance")
            scroll_to_top(page)
            page.wait_for_selector(".stat-grid", timeout=30_000)
            time.sleep(2.5)
            shot(page, "performance.png")
            scroll_main(page, 1050)
            shot(page, "performance_charts.png")
        except Exception as exc:
            print("WARNING: performance tab capture failed:", exc)

        # 5. Dataset & model tab
        try:
            click_tab(page, "Dataset & Model")
            scroll_to_top(page)
            time.sleep(3.0)
            shot(page, "dataset_model.png")
            scroll_main(page, 900)
            shot(page, "dataset_model_arch.png")
        except Exception as exc:
            print("WARNING: dataset tab capture failed:", exc)

        # 6. About & links tab
        try:
            click_tab(page, "About & Links")
            scroll_to_top(page)
            time.sleep(2.0)
            shot(page, "about_links.png")
        except Exception as exc:
            print("WARNING: about tab capture failed:", exc)

        browser.close()

    if console_errors:
        print("Console errors seen:")
        for err in console_errors[:8]:
            print("  -", err[:200])
    print("Screenshot capture complete.")


if __name__ == "__main__":
    main()
