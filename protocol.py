"""Study design, content checks and portable resource packaging. Standard library only."""
from pathlib import Path
import csv,hashlib,json,os,zipfile,sys,shutil
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
ASSETS=ROOT/'assets'
RUNS=ROOT/'runs'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def assets():
    return load(DATA/'assets.json')
def verify():
    for k,h in assets().items():
        p=ASSETS/k
        if not p.is_file() or sha(p)!=h:raise ValueError(f'资源缺失或内容不符 {k}')
def archive(target):
    verify()
    tmp=target.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:
        for k in assets():z.write(ASSETS/k,k)
    tmp.replace(target)
    target.with_suffix('.sha256').write_text(sha(target)+'  '+target.name+'\n')
def install(src):
    with zipfile.ZipFile(src) as z:
        if set(z.namelist())!=set(assets()):raise ValueError('资源包与版本不匹配')
        for k,h in assets().items():
            dst=ASSETS/k
            if dst.exists() and sha(dst)==h:continue
            if not dst.resolve().is_relative_to(ASSETS.resolve()):raise ValueError(k)
            dst.parent.mkdir(exist_ok=True,parents=True)
            tmp=dst.with_suffix(dst.suffix+'.part')
            with z.open(k) as a,tmp.open('wb') as b:shutil.copyfileobj(a,b)
            if sha(tmp)!=h:raise ValueError(k)
            tmp.replace(dst)
    verify()

BATCHES={'broad':(12011,13007,14009),'late':(18121,19121,20123)}
METHODS={'multi':['clean','multi'],'paper':['clean','paper'],'both':['clean','paper','multi']}
MODES=['one','study','full','custom']
def plan(mode,index=193):
    if mode not in MODES or not 0<=index<979:raise ValueError('无效实验配置')
    if mode=='study':
        return [(v['index'],list(seeds)) for b,seeds in BATCHES.items() for v in load(DATA/(b+'_pairs.json')).values()]
    if mode=='full':return [(i,[42]) for i in range(979)]
    return [(index,[12011])]
def passed(e,q):return e<.25 and q<3.
def history():
    rows=[]
    with (DATA/'paired.csv').open(encoding='utf-8-sig') as f:
        for b,s,t,_,a,e,q,d,m,n,p in list(csv.reader(f))[1:]:
            if d not in ('True','False') or passed(float(e),float(q))!=(d=='True'):
                raise ValueError(f'判定与分数不一致 {s} {t} {a}')
            rows.append(dict(batch=b,sid=s,seed=int(t),arm=a,ecapa=float(e),nisqa=float(q),dsr=d=='True',
                        input_quality=float(m),snr=float(n) if n else None,peak=float(p),item=s,dataset='VCTK'))
    return rows
def export(rows):
    import io
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=['item','sid','dataset','seed','arm','ecapa','nisqa','dsr','input_quality','snr','peak'],extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['verify','pack','install'])
    p.add_argument('file',type=Path,nargs='?',default=ROOT.parent/'VoiceCloak-assets.zip')
    a=p.parse_args()
    if a.action=='install':install(a.file)
    elif a.action=='pack':archive(a.file)
    else:verify()
    print(len(assets()),'assets OK')
