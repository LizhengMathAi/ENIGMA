"""Temporary PyTorch optimizer backend in a single, isolated experiment process."""
import torch
import torch.optim.adamw as lib
from contextlib import contextmanager
from point import point

@contextmanager
def backend(counter):
    old=lib._multi_tensor_adamw
    def dispatch(params,grads,exp_avgs,exp_avg_sqs,max_exp_avg_sqs,state_steps,grad_scale,found_inf,*,
                 amsgrad,beta1,beta2,lr,weight_decay,eps,maximize,capturable,differentiable,has_complex):
        assert not (amsgrad or maximize or capturable or differentiable or has_complex or max_exp_avg_sqs)
        assert grad_scale is found_inf is None and (beta1,beta2,eps)==(.9,.95,1.e-8)
        for w,g,m,v,t in zip(params,grads,exp_avgs,exp_avg_sqs,state_steps,strict=True):
            assert t.device.type=='cpu' and t.dtype==torch.float32
            t.add_(1.)
            point(w,g,m,v,lr,int(t.item()),weight_decay)
            counter['calls']+=1
            counter['coordinates']+=w.numel()
    lib._multi_tensor_adamw=dispatch
    try:yield
    finally:lib._multi_tensor_adamw=old
