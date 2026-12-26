"""Paired DiffVC trajectory and perturbation controls. Does not modify prior results."""
import json, argparse
from experiment import root,T,F,sf,device,vocoder,similarity,protect
from voices import Identity,Evaluator,corpus,check
from aligned import read,AlignedAdapter,librosa
from dataset import validated_rows,registrations,local
from runtime_paths import include
include('qualityenv')
import torchmetrics.functional.audio.nisqa as q
q.NISQA_DIR=str(root/'models')
class Panel:
    def __init__(self):
        self.rows=validated_rows()
        self.paths=registrations(self.rows)
        self.reg_cache={}
        self.model=AlignedAdapter()
        self.gen=vocoder()
        self.judge=Evaluator()
        self.identity=Identity()
        self.centers=T.load(corpus/'centers.pt',map_location=device,weights_only=True)
        check(root/'models/nisqa.tar','7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c')

    def select(self,i):
        self.i=i
        r=self.rows[i]
        self.sid=r['sid']
        self.x=read(local(r,'ref'))
        self.s=self.model.mel(read(local(r,'source')))
        self.target=self.centers['F' if r['gender']=='M' else 'M']
        if self.sid in self.reg_cache:
            self.reg=self.reg_cache[self.sid]
            return
        clips=[]
        for path in self.paths[self.sid]:
            if sf.info(path).duration>=2:
                clips.append(read(path))
            else:
                # Short supplementary enrollments: embed the entire utterance.
                w,sr=sf.read(path,dtype='float32',always_2d=True)
                clips.append(T.from_numpy(librosa.resample(w.mean(1),orig_sr=sr,target_sr=22050))[None].to(device))
        vectors=(self.judge(T.cat(clips)) if len({x.shape for x in clips})==1
                 else T.cat([self.judge(x) for x in clips]))
        self.reg=F.normalize(vectors.mean(0),dim=0)
        self.reg_cache[self.sid]=self.reg

    def optimize(self):
        return protect(self.x,self.s,self.target,self.model,steps=50,alpha=4e-5,eps=.002,
                       identity_model=self.identity,sample_score=True,shared_score_noise=True,seed=42)[0]

    @T.no_grad()
    def metrics(self,y,z):
        from core import strict_peak
        peak=strict_peak(self.x,y)
        e=float(self.judge(z)[0]@self.reg)
        mos=float(q.non_intrusive_speech_quality_assessment(z.cpu(),22050)[0,0])
        return dict(ecapa=e,nisqa=mos,dsr=e<.25 and mos<3,peak=peak,
                    snr=float(20*T.log10(self.x.norm()/(self.x-y).norm())) if peak else None)
