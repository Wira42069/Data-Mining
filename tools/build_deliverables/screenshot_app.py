"""Capture screenshots of the running Streamlit demo. Usage: python screenshot_app.py <url> <out_dir> <sample_csv>

Outputs (in out_dir):
  app_overview.png     top of the page with the input form (Profile A)
  app_profile_a.png    result block for Profile A (score, label, actions, explanation chart)
  app_profile_b.png    result block for Profile B
  app_whatif.png       Profile A after switching to a two-year contract with automatic card payment
  app_batch.png        customer-list tab after uploading the sample file
  app_value.png        retention value estimate below the scored list
  app_about.png        about-the-model tab
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

url, out_dir, sample_csv = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out_dir.mkdir(parents=True, exist_ok=True)


def settle(page, text, timeout=60000):
    page.get_by_text(text, exact=False).first.wait_for(timeout=timeout)
    # wait until Streamlit stops showing the "running" indicator
    for _ in range(60):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(1.5)


def result_block(page):
    return page.locator('[data-testid="stHorizontalBlock"]').filter(has_text="Why this score?").last


def choose(page, label, option):
    page.get_by_role("combobox", name=label, exact=True).first.click()
    page.get_by_role("option", name=option, exact=True).first.click()
    time.sleep(0.5)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
    page.goto(url)
    settle(page, "Why this score?")
    page.screenshot(path=str(out_dir / "app_overview.png"))

    # A tall viewport lets Streamlit render every block without its inner scroll area.
    page.set_viewport_size({"width": 1440, "height": 2300})
    time.sleep(1)
    result_block(page).screenshot(path=str(out_dir / "app_profile_a.png"))

    try:
        choose(page, "Contract", "Two year")
        settle(page, "Why this score?")
        choose(page, "Payment Method", "Credit card (automatic)")
        settle(page, "Why this score?")
        result_block(page).screenshot(path=str(out_dir / "app_whatif.png"))
    except Exception as exc:  # the what-if image is optional
        print("what-if screenshot skipped:", exc)

    page.get_by_text("Profile B - loyal DSL customer").first.click()
    settle(page, "Why this score?")
    result_block(page).screenshot(path=str(out_dir / "app_profile_b.png"))

    page.get_by_role("tab", name="Score a customer list").click()
    time.sleep(1)
    page.locator('input[type="file"]').first.set_input_files(sample_csv)
    settle(page, "High risk (call list)")
    expander = page.locator('[data-testid="stExpander"]').first
    expander.screenshot(path=str(out_dir / "app_value.png"))
    expander.locator("summary").first.click()          # collapse it for the list screenshot
    time.sleep(1)
    page.locator('[data-testid="stTabs"]').first.screenshot(path=str(out_dir / "app_batch.png"))

    page.get_by_role("tab", name="About the model").click()
    settle(page, "Selected model")
    page.screenshot(path=str(out_dir / "app_about.png"))
    browser.close()
print("screenshots saved to", out_dir)
