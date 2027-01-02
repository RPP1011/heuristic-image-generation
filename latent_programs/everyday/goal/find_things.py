"""Find the physical things named in free text. WordNet (hand-made dictionary) plus short lists. No model."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import re; from collections import defaultdict,Counter
D=where.DATA+'/wordnet/'
LEX={5:'animal',6:'artifact',8:'body',13:'food',17:'object',18:'person',20:'plant',27:'substance',19:'phenomenon',15:'location'}
PHYS={5,6,8,13,17,18,20,27}
sense=defaultdict(list)                                                   # lemma -> [(count,pos,lexfile,number)]
for l in open(D+'index.sense'):
    k,_,num,cnt=l.split(); a,b=k.split('%'); p,lf=b.split(':')[:2]; sense[a].append((int(cnt),int(p),int(lf),int(num)))
EXC=dict(l.split()[:2] for l in open(D+'noun.exc'))
# Words about the picture, not in it
MEDIA=set("""painting portrait photo photograph picture image illustration art artwork drawing render rendering sketch poster cover print print wallpaper still film movie video screenshot frame scene shot style concept design background foreground detail canvas oil watercolor watercolour pencil ink acrylic charcoal pastel gouache lens camera kodak polaroid
 engine octane artstation deviantart pinterest cgsociety behance instagram studio canon nikon leica sony magazine comic manga anime cartoon game trading card sheet sprite logo icon album book character model figure work masterpiece piece hdr cgi vfx k hd uhd bokeh diorama engraving etching mural fresco mosaic tapestry collage clipart vector
 photography lighting light shadow color colour tone texture line subject object view center surrounding artist painter photographer illustrator museum gallery exhibition award winner fan trend trending master footage series show episode cinema cinematography close closeup macro medium plane format print paper matte ray focus beauty fashion gold""".split())-{"gold","plane"}
STOP=set("a an the of in on at with and or by for from to is are as his her its their he she it they be very no not who that this has have was were up down out over top one two three four five i you we my your me all some other own do does can will just so but if when what how being be been like can will lead set can".split())
def thing(w):
    """the physical-noun reading of a word or phrase, or None"""
    S=sense.get(w)
    if not S: return None
    N=sorted([s for s in S if s[1]==1],key=lambda s:s[3])
    if not N or N[0][2] not in PHYS: return None
    other=sum(s[0] for s in S if s[1]!=1); mine=sum(s[0] for s in N)
    if other>mine or (len(w)<3 and w!='ox'): return None                 # mostly a verb or adjective
    if w=="gold" : return None
    return w
def lemma(w):
    for c in ([EXC[w]] if w in EXC else [])+[w]+([w[:-1]] if w.endswith('s') and not w.endswith('ss') else [])+([w[:-2]] if w.endswith('es') else [])+([w[:-3]+'y'] if w.endswith('ies') else []):
        if c in MEDIA: return ('media',c)
        if thing(c): return ('thing',c)
    return None
def clean(t):
    t=t.lower().replace("'s"," "); t=re.sub(r"\b(art|illustration|painting|painted|drawn|photo|photograph|portrait|directed|made|designed|artwork|concept art)?\s*\bby\b[^,.;|]*(,|$|\.|;|\|)"," , ",t); t=re.sub(r"\b(in the style of|inspired by|in style of|style of)\b[^,.;|]*"," , ",t); return t
def nouns(t):
    out=[]
    for part in re.split(r"[,.;|:()\n]",clean(t)):
        w=re.findall(r"[a-z]+",part); i=0
        while i<len(w):
            for n in (3,2):
                if i+n<=len(w):
                    j='_'.join(w[i:i+n]); c=next((c for c in (j,j[:-1] if j.endswith('s') else j) if thing(c)),None)
                    if c and not(set(c.split('_'))&MEDIA) : out.append(c); i+=n; break
            else:
                if w[i] not in STOP:
                    l=lemma(w[i])
                    if l and l[0]=='thing': out.append(l[1])
                i+=1
    return out
def first(t):
    t=clean(t); P=[p.strip() for p in re.split(r"[,.;|]",t) if p.strip()]; return P[0] if P else ''
# --- corrections read off the 300 most common hits
MEDIA|=set("""colors colours neon cyberpunk vintage moody minimalist key station grain official product facial world universe blender surrealist pixel airbrush chiaroscuro material facing surface scenery disney headshot hearthstone female male blonde asian giant structure runner miniature tarot ornament portal iris steampunk gothic goth punk baroque rococo renaissance
 maya air cell bar bay junior chrome beast native western asian american european japanese chinese russian african british french german italian soul lord_of lights shadows reflection macro_shot daguerreotype realism surrealism impressionism element elements maximalist abstract modern contemporary classical solid liquid volume effect depth polish matter mark master artificial symmetrical hero design decor monochrome pastel composition front background landscape_photography high_resolution blade_runner color_scheme photorealist facial_expression expression pose facial nature symbol adult side back top bottom end middle edge corner line circle square point spot area shape stock sharp fine post pop professional character_design pulp noir retro fantasy horror fiction science dream interior exterior ambient""".split())
NAMES=set("""james john peter tom david michael marc ross trump watson wayne edward thomas simon stephen walter johnson jones lee max ferdinand norman brooks mead musk hopper gurney potter harry george robert william richard charles joseph daniel paul mark donald steven andrew kenneth joshua kevin brian timothy ronald jason jeffrey ryan jacob gary nicholas eric jonathan larry justin scott brandon frank benjamin gregory samuel raymond patrick alexander jack dennis jerry tyler aaron henry adam nathan zachary kyle noah ethan jeremy
 mary patricia jennifer linda elizabeth barbara susan jessica sarah karen nancy lisa margaret betty sandra ashley emily donna michelle carol amanda melissa deborah stephanie rebecca laura sharon cynthia kathleen amy angela shirley anna ruth brenda pamela nicole katherine samantha christine catherine emma scarlett taylor ariana natalie megan margot elon joe barack obama biden putin keanu reeves jordan kanye lebron bob alan tim leonardo brad pitt arnold keira billie mila kim kate steve bill ron jim greg andy danny dan ben sam chris matt ted walt nick alex mike dave gal emilia ana anya arthur albert vincent salvador pablo claude bruce clint ryan gosling johnny depp morgan freeman samuel nicolas cage snoop hillary angela merkel boris queen_elizabeth jesus buddha gandhi lincoln hitler stalin batman superman spiderman spider_man pikachu mario luigi shrek gandalf yoda vader darth goku naruto zelda link sonic joker thanos hulk wolverine deadpool kermit spongebob simpson homer simpsons pokemon marvel godzilla elsa hermione voldemort frodo gollum sauron walter_white saul goodman rick morty bart groot minion minions garfield mickey barbie lara croft geralt ciri witcher overwatch fortnite minecraft skyrim ghibli pixar dc dota warhammer""".split())
EXTRA=set("forest city landscape cloud fire snow storm person people creature crowd village field desert space galaxy rain lightning smoke fog cityscape skyline jungle animal plant flame garden meadow wave town planet humanoid sunset sunrise explosion swamp ruins seascape mist constellation tornado family army group_of_people mech mecha cottage ruin tentacle spacecraft armour spacesuit exoskeleton biomech orb".split())
_t=thing
def thing(w): return None if (w in MEDIA or w in NAMES) else w if w in EXTRA else _t(w)
inst=set()
def named(t): return [w for w in re.findall(r"[a-z]+",first(t)) if w in NAMES]
STYLE=dict(
 boosters="artstation|trending|4 ?k|8 ?k|1 6 k|hdr?|uhd|high(ly)? detail|detailed|masterpiece|award|hyper ?-? ?realis|photo ?-? ?realis|high quality|high resolution|beautiful|stunning|intricate|sharp focus|cgsociety|deviantart|elegant|epic|ultra",
 light="light|glow|volumetric|god ?rays|sunset|golden hour|backlit|shadow|moody|neon|luminous|radiant",
 palette="colou?r|palette|monochrom|black and white|pastel|vibrant|muted|sepia|saturat|tones?\\b",
 medium="oil (on|paint)|painting|watercolou?r|ink\\b|pencil|sketch|drawing|charcoal|gouache|acrylic|illustration|digital art|octane|unreal|render|cel ?-? ?shad|photo|film|kodak|polaroid|grain|matte|engraving|woodcut|pixel art|vector",
 lens="bokeh|depth of field|\\d ?mm|lens|blur|focus|f ?/ ?\\d|macro|fisheye|dof",
 view="close ?-? ?up|wide ?-? ?(angle|shot)|aerial|isometric|from above|from below|low angle|full body|headshot|portrait|centered|symmetr|view|composition",
 geometry="anime|manga|cartoon|chibi|cyberpunk|steampunk|gothic|baroque|rococo|art nouveau|art deco|sci ?-? ?fi|fantasy|surreal|cubis|low ?-? ?poly|abstract|futuristic|dystopian|biomechanical|claymation|lego|pixar|ghibli|disney|caricature|origami",
 artist="\\bby\\b|in the style of|inspired by|style of")
# --- second correction: everyday nouns whose first dictionary sense is abstract ("table"), and adjective+noun pairs ("large white")
def _freq(w,p): return sum(s[0] for s in sense.get(w,()) if s[1] in p)
VOCAB=set(); JUNK=set("hanging serving fed eats helping covering opening loading seating vibes lsd old casting facing system stuff device equipment air high low working day action still focus setting process work low formation place pass race course flight motion direction overhead machine match sport deep good spot pattern cut flip gather nap orang range light shadow photograph picture painting frame stage cover print bar stop step drink can lot park match train_ set board_ ruins_ group visionary impressionist symbolist expressionist cubist futurist twin muscle rings particle".split())
_u=thing
def thing(w):
    if w in MEDIA or w in NAMES or w in JUNK: return None
    if '_' in w:
        a=w.split('_')[0]
        if w in VOCAB: return w
        if _freq(a,(3,5))>_freq(a,(1,)) or a in("old","young","small","large","big","riding","group","body","pair") or _freq(w,(1,))==0: return None
        return _u(w)
    if w in VOCAB: return w
    r=_u(w)
    if r: return r
    N=sorted([s for s in sense.get(w,()) if s[1]==1],key=lambda s:s[3])[:2]
    return w if len(w)>2 and len(N)>1 and N[1][2] in(5,6,13,20) and N[1][0]>=5 and _freq(w,(1,))>=2*_freq(w,(2,3,4,5)) else None
