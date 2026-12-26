"""VoiceCloak v5, Algorithm 1. Single example. Adapter supplies frozen models."""
import torch
import torch.nn.functional as F


def strict_peak(x,y):
    if x.shape!=y.shape or not torch.isfinite(y).all() or y.abs().max()>1:
        raise ValueError('Invalid protected waveform')
    peak=float((y.double()-x.double()).abs().max())
    if not 0<=peak<=.002:
        raise ValueError(f'Waveform budget exceeded: {peak}')
    return peak


def check_export(x,path):
    import soundfile as sf
    data,rate=sf.read(path,dtype='float32')
    if rate!=22050:
        raise ValueError('Unexpected export rate')
    return strict_peak(x.detach().cpu(),torch.from_numpy(data)[None])


def waveform_bounds(x, eps=.002):
    """Representable endpoints rounded inward. Check differences in float64."""
    if not 0 < eps <= .002:
        raise ValueError('The waveform budget must be in (0, 0.002]')
    if not torch.isfinite(x).all() or x.abs().max()>1:
        raise ValueError('Expected finite audio in [-1,1]')
    original=x.detach().double()
    def endpoint(sign):
        z=(original+sign*eps).clamp(-1,1).to(x.dtype)
        return torch.where((z.double()-original).abs()>eps,torch.nextafter(z,x.detach()),z)
    return endpoint(-1),endpoint(1)


def diffusion_time(tick, schedule, inference):
    """Map a one-based optimization index to DiffVC continuous time."""
    if not 1 <= tick <= inference:
        raise ValueError("tick outside inference schedule")
    if schedule == "reverse":
        return 1.0 - (tick - 1) / inference
    if schedule == "forward":
        return tick / inference
    raise ValueError(schedule)


def component_gradient(losses, weights, adv, normalize):
    names = ('id', 'ctx', 'score', 'sem')
    gradients = torch.stack([torch.autograd.grad(loss, adv, retain_graph=i < 3)[0]
                             for i, loss in enumerate(losses)]).flatten(1)
    norms = gradients.norm(dim=1)
    unit = gradients / norms[:, None].clamp_min(1e-12)
    w = adv.new_tensor(weights)
    # Optional ablation only. Preserve lambda after scaling raw gradients.
    result = w @ (unit if normalize else gradients)
    diag = dict(norms=dict(zip(names, norms.tolist())),
                weighted_norms=dict(zip(names, (w.abs()*norms).tolist())),
                cosines=(unit @ unit.T).tolist())
    return result.reshape_as(adv), diag


def similarity(a, b):
    return F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).squeeze()


def semantic_loss(current, original, noise):
    if isinstance(current,tuple):
        return torch.stack([semantic_loss(*triple) for triple in
                            zip(current,original,noise,strict=True)]).mean()
    return 1 - similarity(current,original) + similarity(current,noise)


def protect(ref, src_mel, opposite, model, steps=50, alpha=4e-5, eps=.002,
            t=6, weights=(1., 4.5, 10., .85), seed=42, balance=False, diagnostics=None,
            identity_model=None, sample_score=False, sample_timestep=None,
            shared_score_noise=False, component_log=None, normalize_terms=False, mixer=None,
            random_start_seed=None):
    if mixer is not None and (balance or diagnostics is not None or normalize_terms):
        raise ValueError('Select a single gradient rule')
    if (balance or diagnostics is not None) and (component_log is not None or normalize_terms):
        raise ValueError("Use component options separately from grouped diagnostics")
    x = ref.detach()
    lo,hi=waveform_bounds(x,eps)
    with torch.no_grad():
        embedding = model.speaker(x)
        anchor = embedding if identity_model is None else identity_model(x)
        if anchor.shape != opposite.shape:
            raise ValueError('Identity target and objective must use the same embedding space')
        context, features = model.vc(src_mel, x, t, embedding)
        log_p = context.log_softmax(-1)
        rng = torch.Generator(device=x.device).manual_seed(seed)
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng)
        noise_mel = model.mel(noise)
        if noise_mel.size(-1) != src_mel.size(-1):
            noise_mel = model.mel(torch.randn((1,src_mel.size(-1)*256),device=x.device,
                                              dtype=x.dtype,generator=rng))
        _, target = model.vc(noise_mel, noise, t)
        if sample_timestep is None:
            sample_timestep = sample_score
        if shared_score_noise:
            # Independent streams make fixed-t and sampled-t comparisons use
            # the same semantic target and the same score-noise draws.
            score_rng = torch.Generator(device=x.device).manual_seed(seed + 104729)
            timestep_rng = torch.Generator(device=x.device).manual_seed(seed + 130363)
        else:
            score_rng = rng
            timestep_rng = rng
    adv = x.clone()
    if random_start_seed is not None:
        init_rng = torch.Generator(device=x.device).manual_seed(random_start_seed)
        adv = (x + torch.empty_like(x).uniform_(-eps,eps,generator=init_rng)).clamp(lo,hi)
    history = []
    for step in range(steps):
        if hasattr(model, 'progress'):
            model.progress(step+1)
        adv.requires_grad_(True)
        e = model.speaker(adv)
        h, f = model.vc(src_mel, adv, t, e)
        voice = e if identity_model is None else identity_model(adv)
        tick = int(torch.randint(1,t+1,(1,),generator=timestep_rng,device=x.device)) if sample_timestep else t
        score = (model.estimate(src_mel,adv,tick,e,score_rng) if sample_score
                 else model.score(x,adv,t,e))
        # KL(P||P) has exactly zero gradient. Avoid normalizing roundoff to a
        # full-sized update when the waveform is still the original.
        ctx = F.kl_div(h.log_softmax(-1), log_p, log_target=True, reduction='sum')
        if (normalize_terms or mixer is not None) and step == 0 and random_start_seed is None:
            ctx = ctx * 0
        losses = (1 - similarity(voice, anchor) + similarity(voice, opposite), ctx,
                  torch.linalg.vector_norm(score),
                  semantic_loss(f, features, target))
        total = sum(w * loss for w, loss in zip(weights, losses, strict=True))
        if mixer is not None:
            grad,detail=mixer(losses,weights,adv)
            if component_log is not None:
                component_log.append(dict(t=tick,**detail))
        elif component_log is not None or normalize_terms:
            grad, detail = component_gradient(losses, weights, adv, normalize_terms)
            if component_log is not None:
                component_log.append(dict(t=tick, **detail))
        elif balance or diagnostics is not None:
            identity, = torch.autograd.grad(weights[0]*losses[0], adv, retain_graph=True)
            joint, = torch.autograd.grad(sum(w*l for w,l in zip(weights[1:],losses[1:])), adv)
            ni,nj=identity.norm(),joint.norm()
            if diagnostics is not None:
                diagnostics.append(dict(t=tick,identity_norm=ni.item(),unet_norm=nj.item(),
                                        cosine=similarity(identity,joint).item(),
                                        weighted=[float(w*l.detach()) for w,l in zip(weights,losses)]))
            if balance:
                grad=identity/ni.clamp_min(1e-12)+joint/nj.clamp_min(1e-12)
            else:
                grad=identity+joint
        else:
            grad, = torch.autograd.grad(total, adv)
        if not (torch.isfinite(total) and torch.isfinite(grad).all()):
            raise FloatingPointError('Nonfinite objective or gradient')
        history.append([v.item() for v in losses])
        with torch.no_grad():
            delta = (adv - x + alpha * grad.sign()).clamp(-eps, eps)
            adv = (x + delta).clamp(lo,hi)
            if diagnostics is not None:
                diagnostics[-1].update(peak=float((adv-x).abs().max()),
                    snr=float(20*torch.log10(x.norm()/(adv-x).norm().clamp_min(1e-12))))
    strict_peak(x,adv)
    return adv, history
