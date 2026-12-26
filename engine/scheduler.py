"""Device-local throughput probe and bounded batch scheduling."""
import copy
import gc
import time
from protocol import save, load, METHODS

SIZES = ('serial','auto','1','2','4','8')


def pick(samples):
    ok = [row for row in samples if row.get('seconds') is not None]
    return min(ok, key=lambda row: row['seconds'])['batch'] if ok else 0


def batches(panel, pending, args, folder, progress, state):
    from panel import T,device
    from parallel_opt import optimize
    cuda = device == 'cuda'
    arms = METHODS[args.method][1:]
    tune = folder/'tuning.json'
    def clear():
        gc.collect()
        T.cuda.empty_cache()
    def prepare(items):
        out = []
        for _,i,_ in items:
            panel.select(i)
            out.append(copy.copy(panel))
        return out
    def calibrate():
        results = []
        for b in (1,2,4,8):
            if b>len(pending):
                break
            progress(f'测量每批 {b} 条的优化速度')
            ps = prepare(pending[:b])
            clear()
            T.cuda.reset_peak_memory_stats()
            free,_ = T.cuda.mem_get_info()
            try:
                if b==1:
                    optimize(ps,arms[-1],lambda _:None,steps=2)
                T.cuda.synchronize()
                start = time.monotonic()
                for arm in arms:
                    optimize(ps,arm,lambda _:None,steps=4)
                T.cuda.synchronize()
                elapsed = (time.monotonic()-start)/b
                peak = T.cuda.max_memory_allocated()
                results.append(dict(batch=b,seconds=round(elapsed,5),peak_mb=peak//1048576))
                state['probes'] = list(results)
                if peak*2 > free + T.cuda.memory_allocated():
                    break
            except FloatingPointError:
                if not panel.model.amp:
                    raise
                panel.model.amp=False
                state.update(amp=False,precision_fallback=True)
                return None
            except T.cuda.OutOfMemoryError:
                results.append(dict(batch=b,error='OOM'))
                break
        return dict(batch=pick(results),probes=results,amp=panel.model.amp)
    if args.batch=='auto' and cuda and pending:
        choice = load(tune) if tune.exists() else calibrate()
        clear()
        if choice is None:
            choice=calibrate()
            clear()
        save(tune,choice)
        state.update(choice)
        panel.model.amp=choice['amp']
        size = choice['batch']
    else:
        size = 0 if args.batch in ('serial','auto') else int(args.batch)
    state['batch'] = size
    count = 0
    elapsed = 0.
    while pending:
        started = time.monotonic()
        items = pending[:max(size,1)]
        progress(f'准备 {len(items)} 条录音')
        if cuda:
            T.cuda.reset_peak_memory_stats()
        ps = prepare(items)
        outputs = {}
        failed = False
        if size:
            try:
                free,_ = T.cuda.mem_get_info()
                # Avoid Windows shared-memory spill for oversized manual batches.
                if size>1 and len(ps)*1.5*1024**3 > free+T.cuda.memory_reserved()-T.cuda.memory_allocated():
                    raise T.cuda.OutOfMemoryError('Insufficient activation memory')
                for arm in arms:
                    def report(step):
                        if step==1 or step%5==0:
                            progress(f'批量优化 {arm} · {len(ps)} 条 · {step}/50')
                    outputs[arm] = optimize(ps,arm,report)
            except FloatingPointError:
                if not panel.model.amp:
                    raise
                panel.model.amp=False
                state.update(amp=False,precision_fallback=True)
                failed='precision'
            except T.cuda.OutOfMemoryError:
                failed = True
        if failed:
            outputs.clear()
            clear()
            if failed=='precision':
                progress('检测到非有限梯度，切回 FP32 并重新计算本批')
            else:
                size //= 2
                progress(f'显存不足，缩小批次重试 · {size or "串行"}')
            state.update(batch=size, fallback=True)
            if args.batch=='auto':
                save(tune,dict(batch=size,probes=state.get('probes',[]),amp=panel.model.amp))
            continue
        if cuda:
            state['peak_mb'] = T.cuda.max_memory_allocated()//1048576
        for k,(j,i,seeds) in enumerate(items):
            yield j,i,seeds,ps[k],{arm:values[k] for arm,values in outputs.items()},len(items)
        pending = pending[len(items):]
        count += len(items)
        elapsed += time.monotonic()-started
        state.update(seconds_per_sample=round(elapsed/count,2),eta=round(elapsed/count*len(pending)))
        if cuda:
            state['peak_mb'] = T.cuda.max_memory_allocated()//1048576
        if args.pilot and pending:
            raise InterruptedError
