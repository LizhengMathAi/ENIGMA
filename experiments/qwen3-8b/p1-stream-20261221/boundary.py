"""Keep a shape-varying objective and its adjoint outside the length-keyed recurrence."""
import torch


def paired(data, case, step):
    # Distinct records; no sorting inside the update. Equal total length does
    # not require equal supervision length. D includes M4/M34 (1620 tokens).
    groups = {
        'R': ((48,101,54,47,52,50,103,37,19,33,90,1,77,88,100,43),
              (104,31,26,85,30,56,10,81,73,84,5,0,9,7,106,17)),
        'D': ((39,36,76,25,107,91,89,75,42,41,27,96,93,95,63,'M4'),
              (22,3,78,62,29,38,35,92,55,20,8,2,4,34,82,'M34'))}
    xs,ys = [[f'S{k}' if isinstance(k,int) else k for k in ids] for ids in groups[case]]
    assert len({tuple(data[k]['ids']) for k in xs+ys}) == 32
    for a,b in zip(xs,ys):
        assert len(data[a]['ids']) == len(data[b]['ids'])
        assert data[a]['labels'].count(-100) != data[b]['labels'].count(-100)
    return xs if step == 0 else ys[5:]+ys[:5]


def objective(base,h,y,n):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits = base.lm_head(h[:,-y.shape[1]:,:])
        return base.loss_function(logits=logits,labels=y,vocab_size=base.config.vocab_size)*n


def run(tape,base,x,y,n):
    t = x.numel()
    created = t not in tape.cache
    if created:
        if not tape.cache:
            torch.cuda.synchronize()
            with torch.cuda.stream(tape.stream), torch.random.fork_rng(devices=[0]):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    h = base.model(input_ids=x).last_hidden_state
                objective(base,h,y,n).backward()
                torch._foreach_zero_(tape.grads)
            torch.cuda.synchronize()
        forward,reverse = torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
        src = x.clone()
        with torch.cuda.graph(forward,pool=tape.pool,stream=tape.stream):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h = base.model(input_ids=src).last_hidden_state
        dh = torch.empty_like(h)
        with torch.cuda.graph(reverse,pool=tape.pool,stream=tape.stream):
            h.backward(dh)
        tape.cache[t] = (forward,reverse,src,h.detach(),dh)
    forward,reverse,src,h,dh = tape.cache[t]
    src.copy_(x)
    forward.replay()
    leaf = h.detach().requires_grad_()
    loss = objective(base,leaf,y,n)
    dh.copy_(torch.autograd.grad(loss,leaf)[0])
    reverse.replay()
    return loss.detach(), int(created)
