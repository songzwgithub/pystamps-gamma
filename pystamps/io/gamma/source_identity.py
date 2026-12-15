"""Metadata identity of a GAMMA source project (not a full content checksum)."""
import hashlib
import json
from pathlib import Path


def gamma_metadata_signature(project):
    src=project.source; paths=[src.rslc_tab,src.itab]
    for a in src.acquisitions: paths.extend((a.rslc,a.par,a.mli,a.mli_par))
    for i in src.interferograms: paths.extend((i.diff,i.base,i.diff_par,i.off,i.coherence))
    data=[]
    for path in sorted({str(Path(x).resolve()) for x in paths if x is not None}):
        p=Path(path); s=p.stat()
        if not p.is_file(): raise ValueError(f'not a source file: {p}')
        data.append((path,s.st_size,s.st_mtime_ns,s.st_ino))
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
