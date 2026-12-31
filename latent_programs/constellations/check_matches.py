"""Replay every validation landmark in the browser and check free queries and filters."""

import numpy as np
from playwright.sync_api import sync_playwright

from .data import CACHE, ROOT


def check(page):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_content((CACHE / "matches.html").read_text(), timeout=240000)
    page.locator("#app").wait_for(state="visible", timeout=60000)
    assert page.locator("#cat option").count() == 19
    assert page.locator("#method option").count() == 7
    assert page.locator("#num").get_attribute("max") == "5384"
    page.screenshot(path=CACHE / "inspect.png", full_page=True)
    totals = page.evaluate("""async ()=>{
     const sum=Array.from({length:2},()=>Array.from({length:7},()=>[0,0,0]))
     let data
     for(const row of pairs){
       const [key,a,b,u,v,sizes,span,n]=row
       if(n%128===0)data=await loadChunk(n/128)
       for(let mode=0;mode<2;mode++)for(let m=0;m<7;m++)for(let j=0;j<u.length;j++){
         const t=at(data,n,mode,m,u[j])
         const e=Math.hypot(...t.map((x,z)=>(x-v[j][z])*sizes[z]))/span
         const r=sum[mode][m]
         r[0]++;r[1]+=e;r[2]+=e*e
       }
     }
     return sum
    }""")
    with np.load(ROOT / "distances.npz") as z:
        d = z["distance"]
        expected = np.stack(
            [np.full(d.shape[:2], d.shape[-1]), d.sum(2), (d * d).sum(2)], 2
        )
    np.testing.assert_allclose(totals, expected, rtol=1e-10)
    page.click("#prev")
    page.wait_for_function("document.querySelector('#num').value==='5384'")
    page.select_option("#cat", index=1)
    page.wait_for_function("document.querySelector('#num').value==='1'")
    page.click("#jump")
    page.wait_for_function(
        "document.querySelector('#point').textContent.includes('Hidden')"
    )
    for k in range(7):
        page.select_option("#method", index=k)
        page.wait_for_function("i=>+$('status').dataset.frame.split('/')[2]===i", arg=k)
    page.click("#show")
    assert not page.locator("#show").is_checked()
    page.set_viewport_size({"width": 375, "height": 800})
    page.click("#src", position={"x": 54, "y": 110})
    page.wait_for_function("$('point').textContent.includes('Your point')")
    assert page.evaluate("document.documentElement.scrollWidth<=375")
    assert not errors, errors
    print(
        "all counts, distance sums and squared sums agree",
        d.shape,
        page.locator("#status").inner_text(),
    )


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        check(browser.new_page(viewport={"width": 1050, "height": 880}, offline=True))
        browser.close()
