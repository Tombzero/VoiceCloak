"""All project paths resolve from this checkout; legacy packages are optional."""
from pathlib import Path
import os,sys

project=Path(__file__).resolve().parents[1]
root=project/'assets'
local=project/'.local-runtime'
bundled=(local.exists() and sys.platform=='win32' and sys.prefix==sys.base_prefix
         and sys.version_info[:2]==(3,12) and os.getenv('VOICECLOAK_BUNDLED','1')=='1')
def include(*dirs):
    if bundled:
        base=(project/local.read_text(encoding='utf8').strip()).resolve()
        sys.path[:0]=[str(base/d) for d in dirs if (base/d).is_dir()]
