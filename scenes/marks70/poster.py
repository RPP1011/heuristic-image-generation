"""Save the first screen of the offline viewer for the project page."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import shutil
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True,viewport={'width':1090,'height':960})
    p.goto(Path('studio.html').resolve().as_uri())
    p.wait_for_function("document.querySelector('#cmd').textContent.length>10")
    p.screenshot(path='studio.png',full_page=True)
    b.close()
