"""Rebuild the two dictionaries for distribution with the required WordNet terms."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
with ZipFile('language.zip','w') as z:
    for name in ['terms.json','tree.json','WORDNET-LICENSE.txt']:
        z.writestr(ZipInfo(name),Path(name).read_bytes(),compress_type=ZIP_DEFLATED)
