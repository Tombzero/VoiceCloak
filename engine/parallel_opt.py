"""Batched FP32 defense. Each row has its own targets, gradients and projection.
Keep the same single-example seed streams. Final synthesis always uses AlignedAdapter.
"""
import torch as T
import torch.nn.functional as F
from core import waveform_bounds, strict_peak
from mel_fix import condition, TIMES
from stable_fix import directions


def norm1(g):
    return g / g.abs().sum(-1, keepdim=True).clamp_min(1e-12)


def combine(quality, identity, original):
    a = norm1(quality)
    b = norm1(norm1(identity) + .2 * norm1(original))
    # Search the same ordered weights as stable_fix.merge independently per clip.
    weights = a.new_tensor([1., .75, .5, .25, .125, 0.])[:, None, None]
    choices = a + weights * b
    gains = (choices.sign() * a).sum(-1)
    indices = (gains >= .85).int().argmax(0)
    chosen = choices[indices, T.arange(len(a), device=a.device)]
    return T.where(a.abs().sum(-1, keepdim=True) > 0, chosen, b)


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


def speakers(model, x):
    # VAD duration is variable. Pack only the fixed 160-frame windows.
    parts = [model.partials(row) for row in x.split(1)]
    recurrent = model.sp.lstm
    # cuDNN requires training mode for backward, even for frozen RNN weights.
    if recurrent.dropout != 0 or any(p.requires_grad for p in recurrent.parameters()):
        raise ValueError('Expected frozen dropout-free LSTM')
    old = recurrent.training
    try:
        recurrent.train(x.requires_grad)
        h = recurrent(T.cat(parts))[1][0][-1]
    finally:
        recurrent.train(old)
    v = F.normalize(model.sp.linear(h).relu())
    return F.normalize(T.stack([z.mean(0) for z in v.split([len(p) for p in parts])]))


def optimize(panels, arm, progress, steps=50):
    if arm not in ('multi','paper'):
        raise ValueError(arm)
    m = panels[0].model
    s = T.cat([p.s for p in panels])
    m.batch_cache = dict(source=s, mu=m.net.encoder(s,T.ones_like(s[:,:1])))
    try:
        return _solve(panels, arm, progress, steps, m, s)
    finally:
        del m.batch_cache


def _solve(panels, arm, progress, steps, m, s):
    x = T.cat([p.x for p in panels])
    opposite = T.cat([p.target for p in panels])
    identity = panels[0].identity
    multi = arm == 'multi'
    lo, hi = waveform_bounds(x)
    rng = lambda seed: T.Generator(device=x.device).manual_seed(seed)
    score_rng = rng(42 + 104729)
    time_rng = rng(42 + 130363)
    ticks = [T.randint(1,7,(1,),generator=time_rng,device=x.device) for _ in range(steps)]
    ticks = T.cat(ticks).tolist()
    with T.no_grad():
        e = speakers(m,x)
        anchor = identity(x)
        context, features = m.vc(s,x,6,e)
        log_p = context.log_softmax(-1)
        if getattr(m,'noise_precision',None)!=m.amp:
            noise = T.randn(x[:1].shape,device=x.device,generator=rng(42))
            _,m.noise_target = m.vc(m.mel(noise),noise,6)
            m.noise_precision = m.amp
        target = m.noise_target
        if multi:
            direction = directions(m).repeat_interleave(len(x),0)
            clean = condition(m,x)
            net = m.net.decoder.estimator
            t = net.time_pos_emb(x.new_tensor(TIMES)).repeat_interleave(len(x),0)
            fixed = e.repeat(len(TIMES),1)
            def joint(v):
                return net.cond_block(T.cat([t,v,fixed],1))
            base = joint(clean)
            axis = F.normalize(joint(clean+direction)-base,dim=1)
    y = x.clone()
    momentum = None
    for step,tick in enumerate(ticks):
        progress(step+1)
        y.requires_grad_(True)
        sp = speakers(m,y)
        h, f = m.vc(s,y,6,sp)
        v = identity(y)
        score = m.estimate(s,y,tick,sp,score_rng)
        ctx = F.kl_div(h.log_softmax(-1), log_p, log_target=True, reduction='none').flatten(1).sum(1)
        if multi and step == 0:
            ctx = ctx * 0
        voice = 1 - cosine(v,anchor) + cosine(v,opposite)
        sem = T.stack([1-cosine(a,b)+cosine(a,c) for a,b,c in zip(f,features,target,strict=True)]).mean(0)
        rest = 4.5*ctx + 10*score.flatten(1).norm(dim=1) + .85*sem
        total = voice + rest
        if multi:
            # WavLM has a separate branch. Reuse its gradient in the joint update.
            gv, = T.autograd.grad(voice.sum(), y)
            ident = norm1(gv)
            if step:
                dg, = T.autograd.grad((1-cosine(sp,e)).sum(), y, retain_graph=True)
                ident = ident + norm1(dg)
        grad, = T.autograd.grad((rest if multi else total).sum(),y)
        if multi:
            grad = grad + gv
            cond = condition(m,y)
            raw = ((cond-clean)*direction).sum()/len(TIMES)
            post = ((joint(cond)-base)*axis).sum()/len(TIMES)
            g1, = T.autograd.grad(raw,y,retain_graph=True)
            g2, = T.autograd.grad(post,y)
            q = norm1(g1)+norm1(g2)
            momentum = q if momentum is None else .65*momentum+q
            grad = combine(momentum,ident,grad)
        if not (T.isfinite(total).all() & T.isfinite(grad).all()):
            raise FloatingPointError('Nonfinite batch objective or gradient')
        with T.no_grad():
            delta = (y-x + 4e-5*grad.sign()).clamp(-.002,.002)
            y = (x+delta).clamp(lo,hi)
    strict_peak(x,y)
    return list(y.split(1))
