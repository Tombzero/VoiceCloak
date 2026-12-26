"""The four aligned public pairs, exported as float32 without a second resample."""
from aligned import AlignedAdapter,T,device
from experiment import root,sf
from core import strict_peak

class DemoModel(AlignedAdapter):
    def padded_mel(self,x):
        z=T.stft(x,1024,256,window=self.win_mel,center=False,return_complex=True)
        return (self.b1@(z.abs().square()+1e-9).sqrt()).clamp_min(1e-5).log()

def paths():
    return ('174','2902','1988','6319')

def inputs(sid):
    def load(name):
        v,sr=sf.read(root/'guidance'/f'{sid}_{name}.wav',dtype='float32')
        if sr!=22050:raise ValueError(name)
        return T.from_numpy(v)[None].to(device)
    a,b=load('clean'),load('author')
    return None,a,b,strict_peak(a,b)
