"""Run a resumable paired study, locally or as a child of the web application."""
from protocol import ROOT,RUNS,DATA,ASSETS,METHODS,MODES,load,save,sha,verify,plan,export
import sys,os,re,argparse,platform,time,shutil,traceback
sys.path.insert(0,str(ROOT/'engine'))

def folder(job):
    if not re.fullmatch('[A-Za-z0-9_-]{1,64}',job):raise ValueError('无效任务名')
    return RUNS/job

def collect(f,check=False):
    rows=[]
    for p in sorted(f.glob('*/record.json')):
        r=load(p)
        if check and any(sha(p.parent/n)!=h for n,h in r['files'].items()):raise ValueError(p)
        rows.extend(r['rows'])
    return rows

def main(a):
    f=folder(a.job)
    f.mkdir(parents=True,exist_ok=True)
    schedule=plan(a.mode,a.index)
    state=dict(job=a.job,mode=a.mode,method=a.method,total=len(schedule),done=0,started=time.time(),pid=os.getpid())
    def status(stage,detail,**kw):
        state.update(state=stage,detail=detail,**kw)
        save(f/'status.json',state)
        print(detail,flush=True)
    def progress(msg):
        if (f/'STOP').exists():raise InterruptedError
        status('running',msg)
    def publish():
        tmp=f/'scores.part'
        tmp.write_text(export(collect(f)),encoding='utf-8-sig',newline='')
        os.replace(tmp,f/'scores.csv')
    try:
        progress('校验模型与实验数据')
        verify()
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        from panel import Panel,T,device,sf,q
        T.backends.cudnn.benchmark=False
        T.backends.cudnn.deterministic=True
        T.use_deterministic_algorithms(True)
        from aligned import read
        from stable_fix import improve,strict_peak
        from core import check_export
        from scheduler import batches
        if (a.require_cuda or a.batch.isdigit() or a.amp) and device!='cuda':raise RuntimeError('未检测到可用 CUDA')
        if a.amp and a.batch=='serial':raise ValueError('混合精度仅用于批量优化')
        custom=a.mode=='custom'
        if custom and a.batch!='serial':raise ValueError('自定义录音使用串行模式')
        if custom:
            src=f/'input.wav'
            if a.audio:
                if src.exists() and sha(src)!=sha(a.audio):raise ValueError('请换用新的任务名')
                if not src.exists():shutil.copyfile(a.audio,src)
            info=sf.info(src)
            if info.format not in ('WAV','WAVEX','FLAC') or not 2<=info.duration<=60 or info.channels>2:
                raise ValueError('请选择 2 到 60 秒单声道或双声道 WAV / FLAC')
        from importlib.metadata import version
        cfg=dict(mode=a.mode,method=a.method,batch=a.batch,amp=a.amp,plan=[[i,s] for i,s in schedule],device=device,
                 platform=platform.system(),gpu=T.cuda.get_device_name() if device=='cuda' else None,
                 packages={n:version(n) for n in ('torchaudio','numpy','librosa','scipy','soundfile','transformers','torchmetrics','speechbrain')},
                 torch=str(T.__version__),python=platform.python_version(),assets=sha(DATA/'assets.json'),
                 code={p.relative_to(ROOT).as_posix():sha(p) for p in [ROOT/'run.py',ROOT/'protocol.py',*sorted((ROOT/'engine').glob('*.py')),*sorted((ROOT/'vendor').rglob('*.py'))]},
                 upload=sha(src) if custom else None,group=a.group if custom else None)
        if (f/'config.json').exists():
            previous=load(f/'config.json')
            if previous!=cfg:
                # A v1.0 task without completed samples can restart safely.
                legacy={**previous,'batch':'serial','amp':False,'code':cfg['code']}
                if 'batch' in previous or legacy!=cfg or any(f.glob('*/record.json')):
                    raise ValueError('任务配置或版本已变化，请新建实验')
                save(f/'config.v1.json',previous)
        save(f/'config.json',cfg)
        if not (f/'request.json').exists():
            save(f/'request.json',dict(mode=a.mode,method=a.method,index=a.index,
                                        batch=a.batch,amp=int(a.amp),group=a.group,cuda='1' if a.require_cuda else '0'))
        state.update(device=device,gpu=cfg['gpu'],strategy=a.batch)
        progress(f'加载模型  {device.upper()}')
        p=Panel()
        p.model.amp=a.amp
        state.update(amp=a.amp)
        if a.mode=='study':
            for b in ('broad','late'):
                for v in load(DATA/(b+'_pairs.json')).values():
                    if dict(index=v['index'],**p.rows[v['index']])!=v:raise ValueError('验证清单不一致')
        pending=[]
        for j,(i,seeds) in enumerate(schedule):
            item=f'{i:04d}'
            d=f/item
            record=d/'record.json'
            if record.exists():
                old=load(record)
                if len(old['rows'])!=len(seeds)*len(METHODS[a.method]) or any(sha(d/k)!=h for k,h in old['files'].items()):
                    raise ValueError('已完成样本损坏 '+item)
                state['done']+=1
                continue
            pending.append((j,i,seeds))
        for j,i,seeds,p,computed,width in batches(p,pending,a,f,progress,state):
            item=f'{i:04d}'
            d=f/item
            d.mkdir(exist_ok=True)
            record=d/'record.json'
            r=p.rows[i]
            if custom:
                if r['gender']!=a.group:raise ValueError('所选源说话人的性别与自定义分组不符')
                p.x=read(src)
                p.sid='custom'
            files={}
            rows=[]
            def write(name,v):
                path=d/name
                sf.write(path,v[0].detach().cpu().numpy(),22050,subtype='FLOAT')
                data,sr=sf.read(path,dtype='float32')
                if sr!=22050 or not T.equal(v.detach().cpu(),T.from_numpy(data)[None]):raise ValueError(name)
                files[name]=sha(path)
            for arm in METHODS[a.method]:
                label={'clean':'无防护','paper':'论文基线','multi':'多样例引导'}[arm]
                prefix=f'{j+1}/{len(schedule)}  {p.sid}  {label}'
                p.model.progress=lambda step:progress(f'{prefix}  优化 {step}/50') if step==1 or step%5==0 else None
                if arm=='clean':y=p.x
                elif arm in computed:y=computed[arm]
                elif arm=='paper':y=p.optimize()
                else:y=improve(p,'improved')[0]
                peak=strict_peak(p.x,y)
                write(arm+'.wav',y)
                if check_export(p.x,d/(arm+'.wav'))!=peak:raise ValueError('导出波形错误')
                mos=float(q.non_intrusive_speech_quality_assessment(y.cpu(),22050)[0,0])
                for seed in seeds:
                    progress(f'{prefix}  克隆与评分  {seed}')
                    z=p.model.convert(p.s,y,100,p.gen,'ml',seed)
                    write(f'{arm}_{seed}.wav',z)
                    if custom:
                        metrics=dict(peak=peak,ecapa=None,dsr=None,nisqa=float(q.non_intrusive_speech_quality_assessment(z.cpu(),22050)[0,0]),
                                     snr=float(20*T.log10(y.new_tensor(p.x.norm().item())/(p.x-y).norm())) if peak else None)
                    else:metrics=p.metrics(y,z)
                    rows.append(dict(item=item,sid=p.sid,dataset='Custom' if custom else r['dataset'],seed=seed,arm=arm,input_quality=mos,**metrics))
            save(record,dict(index=i,files=files,rows=rows,batch=width,amp=bool(computed and p.model.amp),engine='parallel' if computed else 'serial'))
            state['done']+=1
            if (j+1)%10==0:publish()
        publish()
        status('done','实验完成，音频和评分已保存')
    except (KeyboardInterrupt,InterruptedError):
        publish()
        status('paused','已暂停，保留已完成的样本')
    except Exception as exc:
        status('error',str(exc)[-400:])
        raise

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--job',default='demo')
    ap.add_argument('--mode',choices=MODES,default='one')
    ap.add_argument('--method',choices=METHODS,default='multi')
    ap.add_argument('--index',type=int,default=193)
    ap.add_argument('--audio',type=__import__('pathlib').Path)
    ap.add_argument('--group',choices=['F','M'],default='F')
    ap.add_argument('--require-cuda',action='store_true')
    from scheduler import SIZES
    ap.add_argument('--batch',choices=SIZES,default='serial')
    ap.add_argument('--pilot',action='store_true',help='pause after the first completed batch')
    ap.add_argument('--amp',action='store_true',help='experimental FP16 DiffVC estimator during parallel optimization')
    args=ap.parse_args()
    target=folder(args.job)
    if (target/'status.json').exists():
        old=load(target/'status.json')
        if old['state']=='running':
            import ctypes
            if os.name=='nt':
                h=ctypes.windll.kernel32.OpenProcess(0x1000,False,old['pid'])
                if h:ctypes.windll.kernel32.CloseHandle(h)
                active=bool(h)
            else:
                try:os.kill(old['pid'],0);active=True
                except ProcessLookupError:active=False
            if active:ap.error('任务正在运行')
    (target/'STOP').unlink(missing_ok=True)
    main(args)
