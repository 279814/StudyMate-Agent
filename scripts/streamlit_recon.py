from pathlib import Path

from playwright.sync_api import sync_playwright

out_dir = Path("scripts/artifacts")
out_dir.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1100})
    page.goto("http://127.0.0.1:8501", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(3000)
    page.screenshot(path=str(out_dir / "streamlit_initial.png"), full_page=True)
    content = page.locator("body").inner_text(timeout=10000)
    print(content[:4000])
    print("TEXTAREA_COUNT", page.locator("textarea").count())
    print("INPUT_COUNT", page.locator("input").count())
    print("BUTTON_COUNT", page.locator("button").count())
    browser.close()
