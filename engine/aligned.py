"""DiffVC notebook frontend, with a differentiable resampling surrogate."""
from experiment import Adapter, A, F, T, device, partial_starts
from runtime_paths import include
include('vad_lib')
import webrtcvad
import numpy as np
import librosa
from scipy.ndimage import binary_dilation

def voiced(wav):
    # Same windowing, round-to-even hangover and dilation as encoder/audio.py.
    samples=480
    audio=wav.detach().cpu().numpy().ravel()
    # Interpolation can overshoot even for in-range input. Saturate before PCM16.
    blocks=np.round(np.clip(audio[:len(audio)//samples*samples],-1,1)*32767).astype('<i2').reshape(-1,samples)
    vad=webrtcvad.Vad(3)
    flags=[vad.is_speech(frame.tobytes(),16000) for frame in blocks]
    if not flags:
        return wav
    smooth=np.convolve(np.pad(flags,(3,4)),np.ones(8)/8,'valid')
    mask=binary_dilation(np.round(smooth).astype(bool),np.ones(7)).repeat(samples)
    if not mask.any():
        return wav
    indices=T.as_tensor(np.flatnonzero(mask),device=wav.device)
    return wav.index_select(-1,indices)

def subtract(mel):
    # inference.ipynb passes the synthesized Mel as both inputs, smoothing_window=1.
    power=(2*mel).exp()
    if power.shape[-1]<=5:
        return mel
    energy=power.sum(1).unfold(-1,5,1).sum(-1)[0,:-1]
    i=int(energy.argmin()) if energy.min()<100000 else 0
    noise=power[...,i:i+5].amin(-1)
    padded=F.pad(noise,(1,1),'replicate')
    floor=T.minimum(padded[:,2:],padded.unfold(1,3,1).sort(-1).values[...,1])[...,None]
    return .5*T.maximum(power-floor,.02*floor).clamp_min(1e-30).log()

class AlignedAdapter(Adapter):
    amp=False
    def __init__(self,schedule='reverse',inference=100):
        super().__init__('partial','paths',schedule,inference)
        self.b1=T.from_numpy(librosa.filters.mel(sr=22050,n_fft=1024,n_mels=80,fmax=8000)).to(device)
        self.b2=T.from_numpy(librosa.filters.mel(sr=16000,n_fft=400,n_mels=40)).to(device)
        self.down=A.transforms.Resample(22050,16000,lowpass_filter_width=32,
                resampling_method='sinc_interp_kaiser',rolloff=.95,beta=10.).to(device)

    def mel(self,x):
        x=x[...,:x.size(-1)//256*256]
        # Equivalent to reflection padding without CUDA's atomic backward.
        padded=T.cat((x[...,1:385].flip(-1),x,x[...,-385:-1].flip(-1)),dim=-1)
        z=T.stft(padded,1024,256,window=self.win_mel,center=False,return_complex=True)
        return (self.b1@(z.abs().square()+1e-9).sqrt()).clamp_min(1e-5).log()

    def partials(self,x):
        # librosa forward value, differentiable windowed sinc backward. The discrete
        # VAD selection is recomputed on each forward and held fixed for backward.
        y=librosa.resample(x.detach().cpu().numpy(),orig_sr=22050,target_sr=16000,
                           res_type=getattr(self,'speaker_resampling','soxr_hq'))
        wav=T.from_numpy(y).to(x)
        if x.requires_grad:
            proxy=self.down(x)
            wav=wav+(proxy-proxy.detach())
        wav=wav*(10**(-30/20)/wav.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()).clamp_min(1.)
        wav=voiced(wav)
        starts=partial_starts(wav.size(-1))
        wav=F.pad(wav,(0,max(0,(starts[-1]+160)*160-wav.size(-1))))
        z=T.stft(wav,400,160,window=self.win_sp,pad_mode='constant',return_complex=True)
        m=(self.b2@z.abs().square()).transpose(1,2)
        return T.cat([m[:,i:i+160] for i in starts])

    def speaker(self,x,mode=None):
        m=self.partials(x)
        with T.backends.cudnn.flags(enabled=False):
            h=self.sp.lstm(m)[1][0][-1]
        return F.normalize(F.normalize(self.sp.linear(h).relu()).mean(0,keepdim=True))

    @T.no_grad()
    def convert(self,s,x,n,gen,mode='ml',seed=42):
        T.manual_seed(seed)
        r=self.mel(x)
        length=lambda v:T.tensor([v.size(-1)],device=v.device)
        y=self.net(s,length(s),r,length(r),self.speaker(x),n,mode)[1]
        return gen(subtract(y)).squeeze(1).clamp(-1,1)

def read(path):
    import soundfile as sf
    y,sr=sf.read(path,dtype='float32',always_2d=True)
    start=(len(y)-2*sr)//2
    if start<0:
        raise ValueError(path)
    y=y[start:start+2*sr].mean(1)
    x=T.from_numpy(librosa.resample(y,orig_sr=sr,target_sr=22050))[None].to(device)
    if not T.isfinite(x).all() or x.std()<1e-6:
        raise ValueError(path)
    return x.clamp(-1,1)
