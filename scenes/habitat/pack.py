"""Bundle the self-contained offline interface without the benchmark archive."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
with ZipFile('habitat_studio.zip','w') as z:
    name='habitat_studio.html'
    item=ZipInfo(name,date_time=(2020,1,1,0,0,0))
    z.writestr(item,Path(name).read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=9)
with ZipFile('habitat_studio.zip') as z:
    assert z.read(name)==Path(name).read_bytes()
