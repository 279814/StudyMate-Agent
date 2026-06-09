from pathlib import Path

from playwright.sync_api import sync_playwright

out_dir = Path("scripts/artifacts")
out_dir.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1100})
    page.goto("http://127.0.0.1:8501", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(3000)

    textarea = page.locator("textarea").first
    textarea.fill("给我根据 MRR 出 2 道自测题，要求包含参考要点")
    page.keyboard.press("Enter")
    page.wait_for_timeout(12000)
    page.wait_for_load_state("networkidle")
    page.screenshot(path=str(out_dir / "streamlit_after_chat.png"), full_page=True)

    print("TITLE", page.locator("h1").inner_text())
    print("CAPTION", page.locator("div[data-testid='stCaptionContainer']").inner_text(timeout=10000))
    body = page.locator("body").inner_text(timeout=20000)
    print(body[:6000])
    browser.close()
