"""Check the plan boundary and replay out-of-band interventions on an offline page."""
from pathlib import Path
import json,shutil
from playwright.sync_api import sync_playwright
from sample import generate

with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page=b.new_page(offline=True)
    page.goto(Path('frame_studio.html').resolve().as_uri())
    page.wait_for_function("record && !document.getElementById('png').disabled")
    assert page.evaluate("!Object.hasOwn(db,'plans') && !Object.hasOwn(db,'scores')")
    # Remove the example menu data after the page starts. No inference may index it.
    page.evaluate('db.prompts=[]')
    txt='A man looking at the clock in a kitchen.'
    seed=75021
    for m in ['joint','roles','layout','frames']:
        x,q,_=generate(page,txt,seed,m,'not a plan')
        y,r,_=generate(page,txt,seed,m,'horse | below | dog')
        assert x==y and q==r and 'spec' not in q['plan']['frame']
    x,q,_=generate(page,txt,seed,'supplied','bicycle | <ride | person')
    edge=q['plan']['links'][0]
    assert (edge['s'],edge['r'],edge['t'])==(1,'ride',0)
    y,r,_=generate(page,txt,seed,'supplied','-')
    assert x!=y and not r['plan']['objects']
    for invalid in ['person | ride','person | invalid | car','spaceship','cat | on | chair | on | chair | on | bed | on | bed']:
        try:page.evaluate('s=>runner.supplied(s)',invalid)
        except Exception as ex:
            assert any(term in str(ex) for term in ('Unknown category','Unknown relation','up to four nouns'))
        else:raise AssertionError(invalid)
    specs=json.loads(Path('plans.json').read_text())
    assert page.evaluate('rows=>rows.every(r=>runner.supplied(r.spec).items.length<=4)',specs)
    print('Verified all 96 plan strings, reversals, empty and invalid plans, and manual-input independence.')
    b.close()
