"""Capture README / showcase screenshots of the running app (light + dark), plus close-up crops.

    streamlit run app.py --server.port 8768 --server.headless true   # terminal 1
    python scripts/screenshots.py                                     # terminal 2

Uses Playwright with the locally installed Chrome (no browser download).
"""
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8768"
OUT = Path(__file__).resolve().parents[1] / "docs" / "screens"
TABS = {"overview": "Overview", "rfm": "RFM segments", "personas": "Personas", "cohorts": "Cohorts", "export": "Export"}
# crop target per tab (CSS selector, or None for the first bordered section)
CROPS = {"overview": ".insights", "rfm": None, "personas": ".pgrid", "cohorts": None}

FIND = """sel => sel ? document.querySelector(sel) : [...document.querySelectorAll('[data-testid=stVerticalBlock]')]
  .find(e => e.offsetParent && getComputedStyle(e).borderTopWidth !== '0px' && e.offsetHeight > 200)"""


def settle(page, ms=2500):
    page.wait_for_timeout(ms)
    for _ in range(60):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(250)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for scheme in ("light", "dark"):
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, color_scheme=scheme)
            page = ctx.new_page()
            page.goto(URL)
            page.locator(".hero").first.wait_for(timeout=90000)
            settle(page, 4000)
            for slug, label in TABS.items():
                page.get_by_role("tab", name=re.compile(label)).click()
                settle(page)
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=OUT / f"{slug}-{scheme}.jpg", type="jpeg", quality=85)
                print("saved", f"{slug}-{scheme}.jpg")
                if scheme == "dark" and slug in CROPS:
                    sel = CROPS[slug]
                    page.evaluate(f"sel => ({FIND})(sel).scrollIntoView({{block: 'start'}})", sel)
                    page.evaluate("window.scrollBy(0, -16)")
                    page.wait_for_timeout(700)
                    box = page.evaluate(f"""sel => {{ const el = ({FIND})(sel); const r = el.getBoundingClientRect();
                        let h = r.height;
                        if (sel === '.insights') {{ const k = document.querySelector('.kpis').getBoundingClientRect(); h = k.bottom - r.top; }}
                        return {{x: r.x, y: r.y, width: r.width, height: Math.min(h, innerHeight - r.y)}}; }}""", sel)
                    page.screenshot(path=OUT / f"crop-{slug}.jpg", type="jpeg", quality=88, clip=box)
                    print("saved", f"crop-{slug}.jpg")
            ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
