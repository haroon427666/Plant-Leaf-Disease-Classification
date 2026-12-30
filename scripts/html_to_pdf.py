"""Render a local HTML report to PDF using Playwright (Chromium / Edge).

Usage:
    python scripts/html_to_pdf.py docs/report.html Project_Report.pdf

Requires Playwright (with Chromium or system Edge/Chrome). Run this helper with
a Python environment that has Playwright installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HEADER = """
<div style="width:100%; font-family: 'Segoe UI', Arial, sans-serif; font-size:7.5pt; color:#6b7c70;
            padding:0 15mm; display:flex; justify-content:space-between; border-bottom:0.4pt solid #d5e0d3; padding-bottom:2mm;">
  <span>CSC-342(L) Artificial Neural Networks and Deep Learning &middot; Final Term Project</span>
  <span>CNN-01 &middot; Plant Leaf Disease Classification</span>
</div>
"""

FOOTER = """
<div style="width:100%; font-family: 'Segoe UI', Arial, sans-serif; font-size:7.5pt; color:#6b7c70;
            padding:0 15mm; display:flex; justify-content:space-between; border-top:0.4pt solid #d5e0d3; padding-top:2mm;">
  <span>Haroon Ajmal Khan Afridi &middot; Reg. No. 15181</span>
  <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
</div>
"""


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/html_to_pdf.py <input.html> <output.pdf>")
    html_path = Path(sys.argv[1]).resolve()
    pdf_path = Path(sys.argv[2]).resolve()
    if not html_path.exists():
        raise FileNotFoundError(html_path)

    with sync_playwright() as p:
        browser = None
        for launcher in (
            lambda: p.chromium.launch(headless=True),
            lambda: p.chromium.launch(channel="msedge", headless=True),
            lambda: p.chromium.launch(channel="chrome", headless=True),
        ):
            try:
                browser = launcher()
                break
            except Exception as exc:
                print("launcher failed:", str(exc).splitlines()[0][:120])
        if browser is None:
            raise SystemExit("No Chromium/Edge/Chrome browser available for Playwright.")

        page = browser.new_page(viewport={"width": 1200, "height": 1600})
        page.goto(html_path.as_uri(), wait_until="networkidle")
        page.emulate_media(media="print")
        try:
            page.evaluate("document.fonts.ready")
        except Exception:
            pass
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template=HEADER,
            footer_template=FOOTER,
            margin={"top": "20mm", "bottom": "18mm", "left": "14mm", "right": "14mm"},
            prefer_css_page_size=False,
        )
        browser.close()
    print(f"PDF written: {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
