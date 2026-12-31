"""Compare all words with the last foreground study at the first fixed seed."""

from zipfile import ZipFile

from discovery.review import SET, tasks
from quality.report import sheet
from referents.generate import ROOT as OLD

from .data import ROOT
from .guided import ROOT as GUIDED


def main():
    seed = SET["seeds"][0]
    mapping = {
        words[0]: key
        for key, (group, words, s) in tasks().items()
        if group != "pair" and s == seed
    }
    terms = SET["words"] + list(SET["lessons"])
    assert len(terms) == len(mapping) == 80
    items = [(mapping[w], f"{w} / {seed}") for w in terms]
    with ZipFile(OLD / "images.zip") as old, ZipFile(GUIDED / "images.zip") as new:
        sheet(
            new,
            items,
            16,
            5,
            134,
            "Earlier and guided backgrounds   /   All 80 terms",
            old,
        ).save(ROOT / "versus.png")


if __name__ == "__main__":
    main()
