import re
STOP=set("a an and at are as by for from in into is it near of on or over the that this there through to under with some sitting standing next two three picture photo image above below across has have very one many large small front back side top up down his her its looking other around behind".split())
def terms(text):
    return {w[:-1] if w.endswith('s') and not w.endswith(('ss','us')) and len(w)>3 else w
            for w in re.findall('[a-z]{3,}',text.lower()) if w not in STOP}
