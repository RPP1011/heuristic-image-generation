from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
with ZipFile('cap_logs.zip','w') as z:
    for g in ('fresh','natural','focus'):
        for suffix in ('','_scores','_boxes','_hashes'):
            path=g+'_cap'+suffix+'.json'
            z.writestr(ZipInfo(path),Path(path).read_bytes(),compress_type=ZIP_DEFLATED)
