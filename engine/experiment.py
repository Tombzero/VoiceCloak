import sys, json, argparse
from pathlib import Path
from runtime_paths import root
vc=root.parent/'vendor/DiffVC'
from runtime_paths import include
include('gpu128',
        '.deps','support','audioextras','audioenv')
sys.path[:0]=[str(vc),str(vc/'hifi-gan')]
if __name__=='__main__':
    sys.modules['experiment']=sys.modules[__name__]
import torch as T, torchaudio as A
import torch.nn.functional as F
import soundfile as sf
from model import DiffVC
from models import Generator
from types import SimpleNamespace
from core import protect, similarity, diffusion_time
T.set_num_threads(4)
T.manual_seed(42)
device='cuda' if T.cuda.is_available() else 'cpu'
if device == 'cuda':
    try:
        (T.ones(1,device=device)+1).item()
    except RuntimeError as exc:
        if 'no kernel image' not in str(exc):
            raise
        print('Incompatible CUDA wheel, using CPU. Install gpu128 for this GPU.',flush=True)
        device='cpu'
print(T.__version__,device,flush=True)

def load(name):
    return T.load(root/'models'/name,map_location='cpu',weights_only=True)

def freeze(net,state):
    net.load_state_dict(state)
    return net.eval().requires_grad_(False).to(device)

def bank(rate,n,k):
    return A.functional.melscale_fbanks(n//2+1,0,8000,k,rate,norm='slaney',mel_scale='slaney').T.to(device)

def partial_starts(samples):
    # DiffVC speaker_encoder/encoder/inference.py, compute_partial_slices defaults.
    frames = samples // 160 + 1
    starts = list(range(0, max(1, frames - 160 + 81), 80))
    if len(starts) > 1 and samples - starts[-1] * 160 < 19200:
        starts.pop()
    return starts

def vocoder():
    cfg = json.loads((vc/'checkpts/vocoder/config.json').read_text())
    return freeze(Generator(SimpleNamespace(**cfg)),load('hifi.pt')['generator'])

class Adapter:
    def __init__(self, speaker_mode='whole', layers='mid', schedule='legacy', inference=100):
        self.schedule,self.inference=schedule,inference
        if speaker_mode not in ('whole', 'partial'):
            raise ValueError('Unknown speaker mode')
        self.speaker_mode=speaker_mode
        if layers not in ('mid','paths'):
            raise ValueError('Unknown layer selection')
        self.layers=layers
        self.net=freeze(DiffVC(80,192,768,2,6,3,.1,4,128,128,True,256,.05,20.),load('diffvc.pt'))
        sp=T.nn.Module()
        sp.lstm=T.nn.LSTM(40,256,3,batch_first=True)
        sp.linear=T.nn.Linear(256,256)
        self.sp=freeze(sp,{k:v for k,v in load('speaker.pt')['model_state'].items() if k not in ('similarity_weight','similarity_bias')})
        self.b1,self.b2=bank(22050,1024,80),bank(16000,400,40)
        self.down=A.transforms.Resample(22050,16000).to(device)
        self.win_mel=T.hann_window(1024,device=device)
        self.win_sp=T.hann_window(400,device=device)

    def mel(self,x):
        z=T.stft(F.pad(x,(384,384),'reflect'),1024,256,window=self.win_mel,center=False,return_complex=True)
        return (self.b1@z.abs()).clamp_min(1e-5).log()

    def speaker(self,x,mode=None):
        mode=mode or self.speaker_mode
        wav=self.down(x)
        if mode=='partial':
            rms=wav.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
            wav=wav*(10**(-30/20)/rms).clamp_min(1.)
            starts=partial_starts(wav.size(-1))
            wav=F.pad(wav,(0,max(0,(starts[-1]+160)*160-wav.size(-1))))
        elif mode!='whole':
            raise ValueError('Unknown speaker mode')
        z=T.stft(wav,400,160,window=self.win_sp,return_complex=True)
        m=(self.b2@z.abs().square()).transpose(1,2)
        if mode=='partial':
            m=T.stack([m[:,i:i+160] for i in starts],1).flatten(0,1)
        with T.backends.cudnn.flags(enabled=False):
            h=self.sp.lstm(m)[1][0][-1]
        e=F.normalize(self.sp.linear(h).relu())
        if mode=='partial':
            e=F.normalize(e.reshape(x.size(0),len(starts),-1).mean(1))
        return e

    def estimate(self,s,x,t,embedding=None,rng=None):
        r=self.mel(x)
        if self.schedule=='legacy':
            s=s[:,:,:s.size(-1)//4*4]
        ms,mr=T.ones_like(s[:,:1]),T.ones_like(r[:,:1])
        dec=self.net.decoder
        cache=getattr(self,'batch_cache',None)
        if cache is not None and s is cache.get('source'):
            mu=cache['mu']
        else:
            mu=self.net.encoder(s,ms)
        u=t/100 if self.schedule=='legacy' else diffusion_time(t,self.schedule,self.inference)
        encoder=self.net.encoder
        # FwdDiffusion.forward has @no_grad. Keep the reference path differentiable.
        mean_ref=(encoder.postnet(encoder.encoder(r,mr),mr) if self.layers=='paths'
                  else encoder(r,mr))
        ref=dec.compute_diffused_mean(r,mr,mean_ref,u)
        xt=dec.compute_diffused_mean(s,ms,mu,u)
        # Match DiffVC.forward: encode unpadded audio, then pad for two downsamples.
        if self.schedule!='legacy':
            pad=(-s.size(-1))%4
            xt,ms,mu=(F.pad(v,(0,pad)) for v in (xt,ms,mu))
        if rng is not None:
            sigma=(1-dec.get_gamma(0,u,p=2.))**.5
            shape=xt.shape if cache is None else xt[:1].shape
            xt=xt+sigma*T.randn(shape,device=xt.device,dtype=xt.dtype,generator=rng)
        if embedding is None:
            embedding=self.speaker(x)
        args=(xt,ms,mu,ref[:,None],mr,embedding,x.new_full((x.size(0),),u))
        if cache is not None and getattr(self,'amp',False):
            with T.autocast('cuda',dtype=T.float16):
                return dec.estimator(*args).float()
        return dec.estimator(*args)

    def vc(self,s,x,t,embedding=None):
        # Only collect during the feature pass. Never retain a graph across calls.
        net=self.net.decoder.estimator
        handles,contexts,features=[],[],[]
        def collect_attention(heads):
            def hook(module,inputs,qkv):
                # Same contraction as DiffVC/model/modules.py LinearAttention.
                b,c,h,w=qkv.shape
                _,k,v=qkv.reshape(b,3,heads,c//(3*heads),h*w).unbind(1)
                if qkv.dtype==T.float16:
                    with T.autocast('cuda',enabled=False):
                        contexts.append(T.einsum('bhdn,bhen->bhde',k.float().softmax(-1),v.float()))
                else:
                    contexts.append(T.einsum('bhdn,bhen->bhde',k.softmax(-1),v))
            return hook
        def feature(module,inputs,out):
            features.append(out.float())
        try:
            if self.layers=='paths':
                for block in net.downs:
                    attn=block[2].fn.fn
                    handles.append(attn.to_qkv.register_forward_hook(collect_attention(attn.heads)))
                for block in net.ups:
                    handles.append(block[3].register_forward_hook(feature))
            else:
                handles.append(net.mid_attn.register_forward_hook(lambda m,i,o:contexts.append(o)))
                handles.append(net.mid_block2.register_forward_hook(feature))
            self.estimate(s,x,t,embedding)
        finally:
            for handle in handles:
                handle.remove()
        if self.layers=='paths':
            return T.stack(contexts).sum(0),tuple(features)
        return contexts[0],features[0]

    def score(self,x,y,t,embedding=None):
        return self.estimate(self.mel(x),y,t,embedding)

    @T.no_grad()
    def convert(self,s,x,n,gen,mode='pf',seed=42):
        if mode not in ('pf','ml','em') or n<1:
            raise ValueError('Invalid diffusion settings')
        T.manual_seed(seed)
        r=self.mel(x)
        length=lambda y:T.tensor([y.shape[-1]],device=device)
        y=self.net(s,length(s),r,length(r),self.speaker(x),n,mode)[1]
        return gen(y).squeeze(1).clamp(-1,1)
