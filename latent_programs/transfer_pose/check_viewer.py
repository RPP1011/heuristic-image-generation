"""Optional smoke test for the offline viewer using Playwright and local Chromium."""

from pathlib import Path
from shutil import which

from playwright.sync_api import sync_playwright

ROOT = Path("cache/transfer_pose")
CHECK = """
async () => {
  let n = 0;
  for (const m of models) {
    $("model").value=m.id;
    $("model").onchange();
    for (const c of m.cases) {
      frameId=c.frame;
      joint=c.control.charCodeAt(0)-65;
      showTab("scores");
      showTest();
      await Promise.all([...document.images].map(im=>im.decode()));
      if (document.images.length!==12) throw Error("missing image");
      showTab("edit");
      const exported=JSON.parse($("program").textContent);
      if (exported.model!==m.id || exported.frame!==frameId ||
          JSON.stringify(Object.values(exported.set))!==JSON.stringify(c.after))
        throw Error("incorrect edit");
      if (!posed.length) throw Error("empty model");
      n++;
    }
  }
  return n;
}
"""


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=which("chromium"))
        page = browser.new_page(viewport={"width": 1050, "height": 1110})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content((ROOT / "viewer.html").read_text())
        page.screenshot(path=str(ROOT / "screen.png"), full_page=True)
        page.click("#edit")
        page.screenshot(path=str(ROOT / "editor.png"), full_page=True)
        assert page.evaluate(CHECK) == 44
        page.set_viewport_size({"width": 390, "height": 830})
        for tab in ("#scores", "#edit"):
            page.click(tab)
            assert page.evaluate("document.body.scrollWidth") == 390
        assert not errors, errors
        browser.close()
        print("44 comparisons and exports verified")


if __name__ == "__main__":
    main()
