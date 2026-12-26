"""Optional multi-reference guidance, independent of enrollment and test scores."""
from core import protect,similarity,strict_peak
from mel_fix import T,F,condition,TIMES

def unit(g):
    if not T.isfinite(g).all():raise FloatingPointError('nonfinite gradient')
    return g/g.abs().sum().clamp_min(1e-12)

def merge(quality,identity,joint,minimum=.85):
    # Preserve the projected quality direction while allowing identity changes.
    a=unit(quality)
    b=unit(unit(identity)+.2*unit(joint))
    if not a.abs().sum():return b,0.,0.
    weights=(1.,.75,.5,.25,.125,0.)
    if minimum==.5:weights=(2.,1.75,1.5,1.25)+weights
    for w in weights:
        step=a+w*b
        gain=float((step.sign()*a).sum())
        if gain>=minimum:return step,w,gain
    raise ArithmeticError('invalid gradient gain')

@T.no_grad()
def directions(m):
    from guidance import inputs,paths
    if not hasattr(m,'stable_direction'):
        rows=[]
        for row in paths():
            _,a,b,_=inputs(row)
            strict_peak(a,b)
            rows.append(F.normalize(condition(m,b,padded=True)-condition(m,a,padded=True),dim=1))
        m.stable_direction=F.normalize(T.stack(rows).mean(0),dim=1)
    return m.stable_direction

def improve(p,tag,*,times=TIMES,axis_ref=None):
    if tag not in ('improved','voice'):raise ValueError(tag)
    m=p.model
    net=m.net.decoder.estimator
    with T.no_grad():
        if axis_ref is None and times!=TIMES:raise ValueError('Missing time-specific reference directions')
        target=directions(m) if axis_ref is None else axis_ref
        clean=condition(m,p.x,times=times)
        if clean.shape!=target.shape:raise ValueError('Direction shape')
        e=m.speaker(p.x)
        t=net.time_pos_emb(p.x.new_tensor(times))
        def joint_condition(v,sp):
            return net.cond_block(T.cat([t,v,sp.expand(len(times),-1)],1))
        base=joint_condition(clean,e)
        axis=F.normalize(joint_condition(clean+target,e)-base,dim=1)
    log=[]
    momentum=None
    def mix(losses,weights,y):
        nonlocal momentum
        voice,=T.autograd.grad(losses[0],y,retain_graph=True)
        total=sum(w*l for w,l in zip(weights,losses,strict=True))
        original,=T.autograd.grad(total,y)
        h=condition(m,y,times=times)
        # Keep the speaker fixed on the quality path to avoid a voice-only shortcut.
        post=joint_condition(h,e)
        raw=((h-clean)*target).sum(1).mean()
        processed=((post-base)*axis).sum(1).mean()
        g1,=T.autograd.grad(raw,y,retain_graph=True)
        g2,=T.autograd.grad(processed,y)
        q=unit(g1)+unit(g2)
        momentum=q if momentum is None else .65*momentum+q
        away=1-similarity(m.speaker(y),e)
        dg,=T.autograd.grad(away,y)
        ident=unit(voice)+(unit(dg) if len(log)>0 else 0.)
        g,w,gain=merge(momentum,ident,original,.5 if tag=='voice' else .85)
        return g,dict(weight=w,gain=gain,raw=float(raw.detach()),post=float(processed.detach()),
                      distance=float(away.detach()))
    y,_=protect(p.x,p.s,p.target,m,identity_model=p.identity,sample_score=True,
                shared_score_noise=True,mixer=mix,component_log=log)
    return y,log
