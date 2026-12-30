"""Build an offline, side-by-side viewer from the actual renders. No external assets."""
from pathlib import Path
from html import escape
import base64
import json
from examples import PROMPTS, CHALLENGES


def url(file):
    return 'url(data:image/jpeg;base64,'+base64.b64encode(Path(file).read_bytes()).decode()+')'


def main():
    sources = json.loads(Path('sources.json').read_text())
    challenges = json.loads(Path('challenges.json').read_text())
    style = '''
*{box-sizing:border-box}
body{background:#f7f5ef;color:#242a27;margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:940px;padding:30px 5vw 70px;margin:auto}
header{border-bottom:1px solid #9ba7a1;display:flex;justify-content:space-between;font:bold 12px monospace;letter-spacing:.09em;padding-bottom:14px;color:#096858}
h1,h2,h3,p{margin:0}h1,h2{font:normal clamp(36px,5vw,55px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:24px 0 16px}
h2{font-size:32px}h3{font-size:19px;font-weight:600}p{margin:8px 0 16px;color:#455551}
a{color:#006558}summary{cursor:pointer;font-size:14px}details{padding:10px 0;overflow-wrap:anywhere}
article{padding:20px 0;border-bottom:1px solid #b6bfba}
.pair,.heads{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}
.heads{font:600 14px system-ui,sans-serif;padding-top:12px}
.tile{aspect-ratio:1;background-size:300% 300%;border-radius:6px;display:grid;place-items:center;background-color:#e4e4dd}
.tile.s{background-size:300% 400%}.tile.more{background-size:300% 100%}
nav{position:sticky;top:0;background:#f7f5efee;backdrop-filter:blur(15px);padding:12px 0;border-bottom:1px solid #b6bfba}
label{cursor:pointer;font-size:14px;color:#245147;background:#e4e8e2;padding:6px 12px;display:inline-block;border-radius:5px}
input{position:absolute;opacity:0}input:focus-visible~nav{outline:solid 2px #227363}
.note{font-size:14px;margin:8px 0 4px}ol{padding-left:22px}li{padding:4px 0}small{color:#61716a}
@media(max-width:560px){main{padding:16px 4vw}header{font-size:10px}h3{font-size:16px}.pair,.heads{gap:6px}.heads,label{font-size:12px}label{padding:6px}article{padding:14px 0}}
'''
    style += '.s{background-image:'+url('sprint.jpg')+'}'
    options = [('primary','Photo blend','preview.jpg'),('aggregate','Mean template','aggregate.jpg'),
               ('fused','Detail fusion','fused.jpg')]
    radios, labels = '', ''
    for key, label, file in options:
        style += f'#{key}:checked~article .tile.ours{{background-image:{url(file)}}}'
        style += f'#{key}:checked~article .tile.more{{background-image:{url("extra_"+key+".jpg")}}}'
        style += f'#{key}:checked~nav label[for={key}]{{background:#0b6154;color:white}}'
        radios += f'<input type="radio" name="mode" id="{key}" {"checked" if key=="primary" else ""}>'
        labels += f'<label for="{key}">{label}</label> '
    body = '''<header><span>HEURISTIC LEARNING / 09</span><span>1024 × 1024</span></header>
<h1>One prompt, two generators</h1>
<p>Compare 12 fixed prompts, one draw each. The left side uses non-neural code. The right side uses NVIDIA SANA-Sprint 1.6B, one step. Each panel shows a 352 px preview. Sharing a seed number does not synchronize different random processes.</p>
<p class="note">Choose a method for the left column. <b>Photo blend</b> warps and recolors a cutout using another photo. <b>Mean template</b> and <b>Detail fusion</b> draw from learned averages and local textures without loading any photographs. Detail fusion gives more weight to sharper areas.</p>'''
    body += radios+'<nav>'+labels+'<div class="heads"><span>Heuristic generator</span><span>SANA-Sprint</span></div></nav>'
    for i, caption in enumerate(PROMPTS+CHALLENGES):
        if i == 9:
            body += '<h2>Beyond object lists</h2><p>The caption model can extract supported nouns, but actions, atmosphere, reflections and art styles fall outside the renderer.</p>'
        col, row = i%3, i//3
        record = sources['scenes'][i] if i<9 else challenges[caption]
        body += f'<article><small>{i+1:02d} / 12 · Seed {331+i}</small><h3>{escape(caption)}</h3>'
        if i >= 9 and record:
            text = ', '.join(((o['color'] or '')+' '+o['name']).strip() for o in record['scene']['objects'])
            body += f'<p class="note">Objects retained by the caption model · {escape(text)}</p>'
        body += '<div class="pair" style="margin-top:12px">'
        if record:
            method = 'ours' if i<9 else 'more'
            body += f'<div role="img" aria-label="Heuristic output" class="tile {method}" style="background-position:{50*col}% {50*(row%3)}%"></div>'
        else:
            body += '<div class="tile">Unsupported prompt</div>'
        body += f'<div class="tile s" role="img" aria-label="SANA-Sprint output" style="background-position:{50*col}% {100*row/3}%"></div></div>'
        if record:
            body += '<details><summary>Photo blend sources</summary><ol>'
            for obj in record.get('objects', record.get('trace')):
                for k in obj['sources']:
                    s = sources['sources'][str(k)]
                    author = escape(s.get('author', 'Name unavailable'))
                    lic = 'by-sa' if s['license']==5 else 'by'
                    body += f'<li>{escape(obj["name"])} · <a href="{escape(s["url"])}">{author} · COCO {s["image"]}</a> · <a href="https://creativecommons.org/licenses/{lic}/2.0/">CC {lic.upper()} 2.0</a></li>'
            body += '</ol></details>'
        body += '</article>'
    body += '''<p class="note">The first method uses masked, recolored and recombined COCO 2017 photographs. Original rights remain with the photographers. Adapted composites are shared under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. The other two methods store grouped templates and texture statistics. External comparison from <a href="https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers">SANA-Sprint</a>. The images here were excluded from quantitative comparisons.</p>'''
    Path('scene_comparison.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Heuristic Learning · Scene comparison</title><style>'+style+'</style><main>'+body+'</main></html>')


if __name__ == '__main__':
    main()
