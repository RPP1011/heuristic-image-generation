"""Replay the entire generation suite, including all reference prompts."""

from quality.render import run

from .generate import ROOT, plan

if __name__ == "__main__":
    run(ROOT, plan)
