"""Independent identity objective and evaluation. Local weights only."""
import sys, io, tarfile, json, hashlib
from experiment import root, device, T, F, A, sf, freeze
from runtime_paths import include
include('.v2')
from transformers import WavLMForXVector
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from speechbrain.lobes.features import Fbank
from speechbrain.processing.features import InputNormalization

corpus=root/'corpus'

def check(path,digest):
    with path.open('rb') as f:
        actual=hashlib.file_digest(f,'md5' if len(digest)==32 else 'sha256').hexdigest()
    if actual!=digest:
        raise ValueError(f'Wrong checksum for {path}')

class Identity:
    def __init__(self):
        path=root/'models/wavlm'
        check(path/'pytorch_model.bin','e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad')
        self.net=WavLMForXVector.from_pretrained(str(path),local_files_only=True).eval().requires_grad_(False).to(device)
        self.down=A.transforms.Resample(22050,16000).to(device)

    def __call__(self,x):
        return F.normalize(self.net(self.down(x)).embeddings,dim=-1)

class Evaluator:
    def __init__(self):
        path=root/'models/ecapa/embedding_model.ckpt'
        check(path,'0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2')
        net=ECAPA_TDNN(input_size=80,channels=[1024,1024,1024,1024,3072],
                        kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192)
        self.net=freeze(net,T.load(path,map_location='cpu',weights_only=True))
        self.fbank=Fbank(n_mels=80).to(device)
        self.norm=InputNormalization(norm_type='sentence',std_norm=False).eval().to(device)
        self.down=A.transforms.Resample(22050,16000).to(device)

    @T.no_grad()
    def __call__(self,x):
        lengths=x.new_ones(x.size(0))
        features=self.norm(self.fbank(self.down(x)),lengths)
        return F.normalize(self.net(features,lengths).squeeze(1),dim=-1)
