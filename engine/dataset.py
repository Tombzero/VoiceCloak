import json,hashlib
from pathlib import Path
from runtime_paths import root
cache=root/'corpus/rebuilt42'
manifest=cache/'manifest.json'
dest=cache/'enrollment'

def local(row,key):
    name=Path(row[key]).name
    if not name or name in ('.','..') or '\\' in name or ':' in name:
        raise ValueError(name)
    return cache/row['dataset']/name

def registrations(rows):
    extras=json.loads((dest/'all.json').read_text())
    used={local(r,key).name for r in rows for key in ('ref','source','enroll')}
    paths={}
    for r in rows:
        sid=r['sid']
        names=extras[sid]
        if len(names)!=5 or len(set(names))!=5 or any(
                '/' in n or '\\' in n or n in used or n.split('_')[0]!=sid or
                not (dest/n).is_file() for n in names):
            raise ValueError(f'Invalid registration: {sid}')
        clips=[local(r,'enroll')]+[dest/n for n in names]
        if paths.setdefault(sid,clips)!=clips:
            raise ValueError('Inconsistent enrollment for '+sid)
    return paths

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def validated_rows():
    rows=json.loads(manifest.read_text())
    if len(rows)!=979 or len({r['ref'] for r in rows})!=979:
        raise ValueError('Expected 979 distinct reference clips')
    for name,n in [('LibriTTS',479),('VCTK',500)]:
        subset=[r for r in rows if r['dataset']==name]
        if len(subset)!=n or sum(r['gender']=='F' for r in subset)!=(n+1)//2:
            raise ValueError('Wrong corpus or gender counts')
    for r in rows:
        if r['sid']==r['source_sid'] or r['ref']==r['enroll'] or r['gender'] not in ('M','F'):
            raise ValueError('Invalid pair')
        for key in ('ref','enroll','source'):
            path=local(r,key)
            if path.stem.split('_')[0]!=r['source_sid' if key=='source' else 'sid'] or not path.is_file():
                raise ValueError(path)
    return rows
