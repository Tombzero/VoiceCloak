"""Local experiment dashboard. Only binds loopback; use SSH forwarding for servers."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from protocol import ROOT,ASSETS,RUNS,DATA,MODES,METHODS,plan,history,load,save,export
from run import folder,collect
from scheduler import SIZES
import argparse,subprocess,threading,sys,time,os,json,re,uuid

lock=threading.Lock()
children={}
web=ROOT/'web'

def hardware():
    try:
        result = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,utilization.gpu',
                                          '--format=csv,noheader,nounits'],text=True,timeout=5,stderr=subprocess.DEVNULL)
        cards = []
        for row in result.splitlines():
            name,total,free,util = [v.strip() for v in row.split(',')]
            cards.append(dict(name=name,total=int(total),free=int(free),util=util))
        return cards
    except (ValueError,OSError,subprocess.SubprocessError):
        return []

def jobs():
    out=[]
    for f in RUNS.glob('*/status.json'):
        v=load(f)
        if v['state']=='running':
            p=children.get(f.parent.name)
            if p and p.poll() is not None:
                v.update(state='error',detail='计算进程退出，请查看任务日志')
            elif not p and not alive(v['pid']):
                v.update(state='paused',detail='上次运行中断，可继续')
        out.append(v)
    return sorted(out,key=lambda x:-x['started'])

def alive(pid):
    if os.name=='nt':
        import ctypes
        h=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
        if h:ctypes.windll.kernel32.CloseHandle(h)
        return bool(h)
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True

def start(params,body):
    if any(p.poll() is None for p in children.values()) or any(j['state']=='running' for j in jobs()):
        raise ValueError('已有任务运行中，请先暂停或等待完成')
    if not (ASSETS/'models/diffvc.pt').is_file():raise ValueError('请按迁移说明安装资源包')
    job=params.get('resume')
    if job:
        f=folder(job)
        if (f/'request.json').exists():
            params=load(f/'request.json')
        elif (f/'config.json').exists():
            cfg=load(f/'config.json')
            params=dict(mode=cfg['mode'],method=cfg['method'],index=cfg['plan'][0][0],batch=cfg.get('batch','serial'),amp=int(cfg.get('amp',False)),
                        group=cfg['group'] or 'F',cuda='1' if cfg['device']=='cuda' else '0')
        else:
            raise ValueError('请用原命令继续该命令行任务')
    else:
        job=time.strftime('%Y%m%d-%H%M%S-')+uuid.uuid4().hex[:5]
        f=folder(job)
    mode=params['mode']
    method=params['method']
    idx=int(params.get('index',193))
    group=params.get('group','F')
    batch=params.get('batch','serial')
    if batch not in SIZES or (mode=='custom' and batch!='serial'):raise ValueError('批次参数无效')
    if str(params.get('amp'))=='1' and batch=='serial':raise ValueError('混合精度仅支持批量模式')
    if mode not in MODES or method not in METHODS or group not in ('F','M'):raise ValueError('参数无效')
    total=len(plan(mode,idx))
    if not f.exists():
        if mode=='custom' and not body:raise ValueError('请选择音频')
        f.mkdir(parents=True)
        save(f/'request.json',params)
        if mode=='custom':(f/'input.wav').write_bytes(body)
    cmd=[sys.executable,'-u',str(ROOT/'run.py'),'--mode',mode,'--index',str(idx),'--method',method,'--job',job,'--group',group]
    cmd.extend(['--batch',batch])
    if params.get('cuda')=='1':cmd.append('--require-cuda')
    if str(params.get('amp'))=='1':cmd.append('--amp')
    if params.get('pilot')=='1' and not (f/'config.json').exists():cmd.append('--pilot')
    with (f/'run.log').open('ab') as log:
        children[job]=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    return dict(job=job,total=total)

def audio(job,item,arm,seed):
    if arm not in ('clean','multi','paper') or not re.fullmatch('[0-9]{0,8}',seed):raise ValueError('音频无效')
    if job=='history':
        if not re.fullmatch('p[0-9]{3}',item):raise ValueError('未知录音')
        base=ASSETS/'examples'/item
        suffix='_'+seed if seed else '_protected'
    else:
        if not re.fullmatch('[0-9]{4}',item):raise ValueError('未知录音')
        base=folder(job)/item
        suffix='_'+seed if seed else ''
    return base/(arm+suffix+'.wav')

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,data,mime='application/json; charset=utf-8',code=200):
        if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(data)
    def route(self,post):
        host=self.headers.get('Host','')
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:\d+)?',host):raise ValueError('只允许本机连接')
        url=urlsplit(self.path)
        path=url.path
        p={k:v[0] for k,v in parse_qs(url.query).items()}
        job=p.get('job','history')
        if post:
            if self.headers.get('X-VoiceCloak')!='1' or self.headers.get('Origin','http://'+host)!='http://'+host:
                raise ValueError('请求来源错误')
            n=int(self.headers.get('Content-Length',0))
            if not 0<=n<=25*1024**2:raise ValueError('音频请控制在 25 MB 以内')
            body=self.rfile.read(n)
            with lock:
                if path=='/start':return self.send(start(p,body))
                if path=='/pause':
                    if load(folder(job)/'status.json')['state']!='running':raise ValueError('任务未运行')
                    (folder(job)/'STOP').touch()
                    return self.send(dict(ok=True))
        elif path in ('/','/style.css','/main.js'):
            name,mime={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),'/main.js':('main.js','text/javascript')}[path]
            return self.send((web/name).read_bytes(),mime+'; charset=utf-8')
        elif path=='/hardware':
            return self.send(hardware())
        elif path=='/jobs':
            return self.send(dict(jobs=jobs(),ready=(ASSETS/'models/diffvc.pt').is_file()))
        elif path=='/samples':
            rows=load(ASSETS/'corpus/rebuilt42/manifest.json')
            return self.send([dict(index=i,sid=r['sid'],source=r['source_sid'],gender=r['gender'],dataset=r['dataset']) for i,r in enumerate(rows)])
        elif path in ('/results','/scores.csv'):
            rows=history() if job=='history' else collect(folder(job))
            if path=='/scores.csv':return self.send(export(rows).encode('utf-8-sig'),'text/csv; charset=utf-8')
            return self.send(rows)
        elif path=='/audio':
            return self.send(audio(job,p['item'],p['arm'],p.get('seed','')).read_bytes(),'audio/wav')
        self.send(dict(error='没有此页面'),code=404)
    def dispatch(self,post):
        try:self.route(post)
        except (BrokenPipeError,ConnectionResetError):pass
        except FileNotFoundError:self.send(dict(error='尚无文件，请确认已安装资源包'),code=404)
        except (ValueError,KeyError,OSError) as exc:self.send(dict(error=str(exc)),code=400)
    def do_GET(self):self.dispatch(False)
    def do_POST(self):self.dispatch(True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',type=int,default=8765)
    port=ap.parse_args().port
    http=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'VoiceCloak  http://127.0.0.1:{port}',flush=True)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:http.server_close()
