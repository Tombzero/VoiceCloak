"""Optional reference-conditioning experiment. Does not change Algorithm 1."""
from core import waveform_bounds,strict_peak
import torch as T
import torch.nn.functional as F

TIMES=(.95,.65,.35,.15,.05)

def condition(m,x,padded=False,serial=False,*,times=TIMES):
    # DiffVC.forward encodes the reference before mixing it at each time.
    if padded:
        from guidance import DemoModel
        r=DemoModel.padded_mel(m,x)
    else:
        r=m.mel(x)
    mask=T.ones_like(r[:,:1])
    enc=m.net.encoder
    mean=enc.postnet(enc.encoder(r,mask),mask)
    dec=m.net.decoder
    net=dec.estimator
    batch=T.cat([dec.compute_diffused_mean(r,mask,mean,u) for u in times])
    emb=net.mlp(net.time_pos_emb(x.new_tensor(times)))
    if serial or r.shape[-1]>600:
        # The frozen block uses instance normalization, so times are independent.
        # Recompute one time at a time in backward to bound activation memory.
        from torch.utils.checkpoint import checkpoint
        def block(z,t):
            return net.ref_block(z[:,None],mask[:,None],t)
        return T.cat([checkpoint(block,z,t,use_reentrant=False,preserve_rng_state=False)
                      if z.requires_grad else block(z,t)
                      for z,t in zip(batch.split(1),emb.split(1))])
    if r.size(0)>1:
        return net.ref_block(batch[:,None],mask[:,None].repeat(len(times),1,1,1),
                             emb.repeat_interleave(r.size(0),0))
    return net.ref_block(batch[:,None],mask[:,None].expand(len(times),-1,-1,-1),emb)
