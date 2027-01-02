"""Fetch the public text used by prompts_cov.py into cache/everyday (about 210 MB): DiffusionDB metadata (CC0), PartiPrompts, COCO val2017 captions, WordNet."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import json,urllib.request,zipfile
D=where.DATA; os.makedirs(D,exist_ok=True)
for f,u in {"diffusiondb.parquet":"https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata.parquet","parti.tsv":"https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv",
 "coco_val.parquet":"https://huggingface.co/datasets/phiyodr/coco2017/resolve/main/data/validation-00000-of-00001-e3c37e369512a3aa.parquet","wordnet.zip":"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip"}.items():
    if not os.path.exists(f"{D}/{f}"): print(f,flush=True); urllib.request.urlretrieve(u,f"{D}/{f}.part"); os.rename(f"{D}/{f}.part",f"{D}/{f}")
zipfile.ZipFile(D+"/wordnet.zip").extractall(D)
import pyarrow.parquet as q
t=q.read_table(D+"/diffusiondb.parquet",columns=["prompt","prompt_nsfw"]).to_pandas(); t["p"]=t.prompt.str.strip().str.lower()
u=t[t.prompt_nsfw<.2].drop_duplicates("p"); u=u[u.p.str.len()>0]; json.dump(u.sample(20000,random_state=1).p.tolist(),open(D+"/diffusiondb_sample.json","w")); print(len(u),"unique prompts, 20000 sampled")
