"""Every path in one place. Set CAWL to cawl-inferior/src if it is not cloned next to this repo."""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); LATENT=os.path.dirname(HERE); REPO=os.path.dirname(LATENT); GOAL=HERE+"/goal"; FIT=HERE+"/fit"
CAWL=os.environ.get("CAWL",os.path.join(os.path.dirname(REPO),"cawl-inferior","src")); DATA=os.environ.get("EVERYDAY_DATA",LATENT+"/cache/everyday")
if not os.path.isdir(CAWL+"/rulelab"): sys.exit(f"cawl-inferior not found at {CAWL}. Clone github.com/RPP1011/cawl-inferior next to this repo, or set CAWL to its src folder.")
sys.path[:0]=[p for p in (HERE,CAWL,LATENT) if p not in sys.path]
