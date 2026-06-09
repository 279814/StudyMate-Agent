from pathlib import Path

from playwright.sync_api import sync_playwright

out_dir = Path("scripts/artifacts")
out_dir.mkdir(parents=True, exist_ok=True)
message = "请根据 MRR 生成 2 道简洁自测题，并给出参考要点"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1100})
    page.goto("http://127.0.0.1:8501", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(3000)

    print("BUTTONS_BEFORE")
    for i in range(page.locator("button").count()):
        btn = page.locator("button").nth(i)
        print(i, btn.inner_text(timeout=2000), btn.get_attribute("aria-label"), btn.get_attribute("data-testid"), btn.is_enabled())

    textarea = page.locator("textarea").first
    print("TEXTAREA", textarea.get_attribute("placeholder"), textarea.get_attribute("data-testid"))
    textarea.fill(message)
    page.wait_for_timeout(500)

    print("BUTTONS_AFTER_FILL")
    for i in range(page.locator("button").count()):
        btn = page.locator("button").nth(i)
        print(i, btn.inner_text(timeout=2000), btn.get_attribute("aria-label"), btn.get_attribute("data-testid"), btn.is_enabled())

    submit = page.locator("[data-testid='stChatInputSubmitButton']")
    if submit.count() == 0:
        # fallback: click the last enabled button near the chat input
        submit = page.locator("button").last
    submit.click(force=True)
    page.wait_for_timeout(30000)
    page.wait_for_load_state("networkidle")
    page.screenshot(path=str(out_dir / "streamlit_precise_after_submit.png"), full_page=True)

    body = page.locator("body").inner_text(timeout=30000)
    print("HAS_MESSAGE", message in body)
    print("HAS_ASSISTANT_CONTENT", "参考要点" in body and "MRR" in body)
    print("BODY_START")
    print(body[:10000])
    browser.close()
