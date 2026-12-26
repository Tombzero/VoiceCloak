"""Check saved audio and recompute reference/clone metrics without re-optimizing."""
import argparse
import math
from collections import Counter
from app import audio
from protocol import DATA, METHODS, load, verify, history, plan, passed, export
from run import folder, collect


def expected(job,partial=False):
    if job == 'history':
        lookup = {sid: v['index'] for b in ('broad','late')
                  for sid,v in load(DATA/(b+'_pairs.json')).items()}
        rows = history()
        mode, method = 'study', 'both'
        schedule = plan(mode)
        for row in rows:
            row['index'] = lookup[row['sid']]
    else:
        path = folder(job)
        cfg = load(path/'config.json')
        mode, method = cfg['mode'], cfg['method']
        schedule = plan(mode, cfg['plan'][0][0])
        rows = collect(path, True)
        for row in rows:
            row['index'] = int(row['item'])
        if (path/'scores.csv').read_bytes() != export(rows).encode('utf-8-sig'):
            raise ValueError('scores.csv 与样本记录不一致')
    keys = Counter((i,s,a) for i,seeds in schedule for s in seeds for a in METHODS[method])
    if partial and job!='history':
        if not rows:
            raise ValueError('没有可复核的完整样本')
        done = {r['index'] for r in rows}
        keys = Counter({k:v for k,v in keys.items() if k[0] in done})
    if keys != Counter((r['index'],r['seed'],r['arm']) for r in rows):
        raise ValueError('样本、种子或实验组不完整')
    for r in rows:
        if not 0 <= r['peak'] <= .002 or not math.isfinite(r['nisqa']):
            raise ValueError(r)
        if mode != 'custom' and passed(r['ecapa'],r['nisqa']) != r['dsr']:
            raise ValueError(r)
    return rows


def rescore(job, rows, tolerance):
    from panel import Panel, sf, T, device, q
    from core import strict_peak
    panel = Panel()
    errors = Counter()
    counts = Counter()
    flips = 0
    def read(item, arm, seed=''):
        x,sr = sf.read(audio(job,item,arm,str(seed)),dtype='float32')
        if sr != 22050 or x.ndim != 1:
            raise ValueError(item)
        return T.from_numpy(x)[None].to(device)
    def quality(x):
        return float(q.non_intrusive_speech_quality_assessment(x.cpu(),22050)[0,0])
    last = None
    refs = {}
    for r in rows:
        item,arm = r['item'],r['arm']
        if last != item:
            panel.select(r['index'])
            original = read(item,'clean')
            if r['dataset'] == 'Custom':
                panel.x = original
            elif r['sid'] != panel.sid or not T.equal(original,panel.x):
                raise ValueError('原始音频或说话人不匹配 '+item)
            refs.clear()
            last = item
        if arm not in refs:
            y = read(item,arm)
            refs[arm] = y,quality(y)
        y,ref_q = refs[arm]
        if strict_peak(panel.x,y) != r['peak']:
            raise ValueError('扰动记录不一致 '+item)
        z = read(item,arm,r['seed'])
        m = {'nisqa':quality(z)} if r['ecapa'] is None else panel.metrics(y,z)
        m['input_quality'] = ref_q
        for k in ('ecapa','nisqa','input_quality'):
            if k in m:
                delta = abs(m[k]-r[k])
                if not math.isfinite(delta):
                    raise ValueError(k)
                errors[k] = max(errors[k],delta)
        counts[arm] += int(bool(m.get('dsr')))
        flips += m.get('dsr') != r['dsr']
    print('max_abs_error',dict(errors),'joint',dict(counts),'changed',flips)
    if flips or max(errors.values()) > tolerance:
        raise SystemExit('评分差异超出允许范围')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job',default='history')
    parser.add_argument('--rescore',action='store_true')
    parser.add_argument('--partial',action='store_true',help='check completed samples in a paused task')
    parser.add_argument('--tolerance',type=float,default=1e-4)
    args = parser.parse_args()
    verify()
    rows = expected(args.job,args.partial)
    print('partial' if args.partial else 'verified',len(rows),'rows',dict(Counter(r['arm'] for r in rows if r['dsr'])))
    if args.rescore:
        rescore(args.job,rows,args.tolerance)
