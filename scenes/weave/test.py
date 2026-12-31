"""Replay the benchmark scene and verify the standalone inspector."""
from draw import *
from playwright.sync_api import sync_playwright
import shutil,tempfile
from subprocess import run
def test():
    ref=Path('fresh/weave/07-0.png')
    scene=Path('hydrant.png')
    assert scene.read_bytes()==ref.read_bytes()
    with tempfile.TemporaryDirectory() as t:
        alt=Path(t)/'alt.png'
        run(['python','draw.py','--replay','hydrant.json','--offline','--out',str(alt)],check=True)
        assert alt.read_bytes()==scene.read_bytes()
        with sync_playwright() as pw:
            b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
            page=b.new_page(offline=True,viewport={'width':390,'height':860})
            page.goto(Path('hydrant.html').resolve().as_uri())
            page.wait_for_selector('body[data-ready=yes]')
            assert page.evaluate('document.body.scrollWidth<=390')
            assert page.locator('#patches canvas').count()==4
            def export():
                with page.expect_download() as download:page.click('#save')
                f=download.value.path()
                return cv.imread(str(f))
            assert np.array_equal(export(),cv.imread(str(scene)))
            page.locator('#pic').click(position={'x':88,'y':96})
            page.select_option('#band','1024')
            assert 'Band coordinate' in page.inner_text('#position')
            page.locator('#mix').focus()
            page.keyboard.press('Home')
            assert page.inner_text('#amount')=='0%'
            assert not np.array_equal(export(),cv.imread(str(scene)))
            b.close()
    with zipfile.ZipFile('inspector.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for suffix in ['html','png','json']:z.write('hydrant.'+suffix)
    print('VERIFIED')
if __name__=='__main__':test()
