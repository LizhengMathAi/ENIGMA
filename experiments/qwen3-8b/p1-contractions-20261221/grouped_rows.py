"""Propagate independent sample segments through the row axis of each shared contraction."""
from types import MethodType
from time import perf_counter
import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from adjoint import norm,turn,untwist
from blocks import record,direct
from collect import Collect,suffix
from partition import program,project

def attention(q,k,v):
    a=q[0].view(8,4,-1,128)
    b=k[0,:,None].expand(8,4,-1,128)
    c=v[0,:,None].expand(8,4,-1,128)
    saved=torch.ops.aten._scaled_dot_product_efficient_attention(a,b,c,None,True,0.,True,scale=128**-.5)
    return saved[0].reshape(1,32,-1,128).transpose(1,2).contiguous().view(1,-1,4096),(a,b,c,*saved)

def att_grad(d,saved):
    a,b,c,*state=saved
    do=d.view(1,-1,32,128).transpose(1,2)[0].view(8,4,-1,128)
    q,k,v,_=torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        do,a,b,c,None,*state,0.,[True,True,True,False],True,scale=128**-.5)
    return q.reshape(1,32,-1,128),k.sum(1)[None],v.sum(1)[None].transpose(1,2).contiguous().view(1,-1,1024)

class Sweep:
    def __init__(self,ks,c,s,group):
        self.ks,self.c,self.s,self.group=ks,c,s,group
        self.plans={}
        self.normalize=norm
    def mat(self,x,w,tr=False):
        sig=(*w.shape,tr)
        if sig not in self.plans:self.plans[sig]=program(self.ks,*sig)
        xs=x.split(self.ks,1)
        wt=w if tr else w.t()
        out=project(xs,wt,self.plans[sig]) if self.group else [y@wt for y in xs]
        return torch.cat(out,1)
    def pull(self,d,w,terms):
        f,r,z=terms
        a=(d*w).float()
        dr=(a*f).sum(-1,True)
        dx=a*r+((dr*(-.5))*r.pow(3)/f.size(-1))*(2.*f)
        gs=(d*z).split(self.ks,1)
        dw=gs[0].sum_to_size(w.size())
        for g in gs[1:]:dw.add_(g.sum_to_size(w.size()))
        w.grad=dw
        return dx.to(torch.bfloat16)
    def propagate(self,x,p,u):
        h,t=self.normalize(x,u[0])
        q,a=self.normalize(self.mat(h,p[0]).view(1,-1,32,128),u[1])
        k,b=self.normalize(self.mat(h,p[1]).view(1,-1,8,128),u[2])
        v=self.mat(h,p[2]).view(1,-1,8,128).transpose(1,2)
        q=turn(q.transpose(1,2),self.c,self.s)
        k=turn(k.transpose(1,2),self.c,self.s)
        out,state=zip(*(attention(*qkv) for qkv in zip(*(r.split(self.ks,2) for r in (q,k,v)))))
        out=torch.cat(out,1)
        r=x+self.mat(out,p[3])
        z,l=self.normalize(r,u[3])
        f=self.mat(z,p[4])
        g=self.mat(z,p[5])
        y=torch.nn.functional.silu(f)
        mid=y*g
        return r+self.mat(mid,p[6]),(h,t,a,b,state,out,z,l,f,g,y,mid)
    def transpose(self,d,p,u,tape):
        h,t,a,b,state,out,z,l,f,g,y,mid=tape
        e=self.mat(d,p[6],True)
        dup=e*y
        dg=torch.ops.aten.silu_backward(e*g,f)
        dr=self.pull(self.mat(dup,p[5],True)+self.mat(dg,p[4],True),u[3],l)
        ds=d+dr
        do=self.mat(ds,p[3],True)
        head,keys,val=zip(*(att_grad(j,ctx) for j,ctx in zip(do.split(self.ks,1),state)))
        dq=self.pull(untwist(torch.cat(head,2),self.c,self.s),u[1],a).reshape(1,-1,4096)
        dk=self.pull(untwist(torch.cat(keys,2),self.c,self.s),u[2],b).reshape(1,-1,1024)
        dv=torch.cat(val,1)
        dh=(self.mat(dv,p[2],True)+self.mat(dk,p[1],True))+self.mat(dq,p[0],True)
        dx=ds+self.pull(dh,u[0],t)
        return dx,[(dq,h),(dk,h),(dv,h),(ds,out),(dg,z),(dup,z),(d,mid)]

class Tree(Sweep):
    def __init__(self,*args):
        super().__init__(*args)
        self.normalize=self.project_row
    @staticmethod
    def project_row(x,w):
        from treeops import kernel
        r=torch.empty((*x.shape[:-1],1),device=x.device,dtype=torch.float32)
        y,_=kernel(x,w,r)
        return y,(x,r)
    def pull(self,d,w,terms):
        from treeops import kernel
        x,r=terms
        dx,prod=kernel(x,w,r,d)
        gs=prod.split(self.ks,1)
        dw=gs[0].sum_to_size(w.size())
        for g in gs[1:]:dw.add_(g.sum_to_size(w.size()))
        w.grad=dw
        return dx

class Rows(Collect):
    def __init__(self,base,commit,meter,group,tree=False):
        super().__init__(base,commit,meter,True)
        self.group=group
        self.sweep=Tree if tree else Sweep
        self.layers=[]
        for block in base.model.layers:
            a,m=block.self_attn,block.mlp
            p=[x.weight for x in (a.q_proj,a.k_proj,a.v_proj,a.o_proj,m.gate_proj,m.up_proj,m.down_proj)]
            u=[x.weight for x in (block.input_layernorm,a.q_norm,a.k_norm,block.post_attention_layernorm)]
            self.layers.append((p,u))
        def head(model,*,inputs_embeds,input_ids=None,attention_mask=None,position_ids=None,
                  past_key_values=None,use_cache=None,cache_position=None,**kw):
            assert input_ids is attention_mask is position_ids is past_key_values is cache_position is None
            assert not use_cache
            return BaseModelOutputWithPast(last_hidden_state=model.norm(inputs_embeds))
        base.model.forward=MethodType(head,base.model)
    def outputs(self,net,x,ks,records,total):
        losses,grads=[],[]
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for chunk,row in zip(x.split(ks,1),records):
                h=chunk.detach().requires_grad_()
                y=torch.tensor([suffix(row)],device='cuda')
                args=dict(inputs_embeds=h,labels=y,logits_to_keep=y.shape[1])
                from swift.trainers import Seq2SeqTrainer
                loss=Seq2SeqTrainer.compute_loss(self.ctx,net,args,num_items_in_batch=None)*((y[:,1:]!=-100).sum()/total)
                loss.backward()
                losses.append(loss.detach())
                grads.append(h.grad)
        return torch.cat(grads,1),losses
    @torch.no_grad()
    def step(self,net,base,opt,sched,records,compact):
        assert len(records)==16 and compact and net.training
        ps=list(net.parameters())
        w=base.model.embed_tokens.weight
        assert ps[0] is w and all(p.grad is None for p in ps)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        lr=opt.param_groups[0]['lr']
        ks=[len(r['ids']) for r in records]
        total=sum(sum(v!=-100 for v in row['labels']) for row in records)
        assert (sum(ks),total) in ((795,518),(1142,842))
        ids=torch.tensor([v for row in records for v in row['ids']],device='cuda')
        unique,inv=ids.unique(return_inverse=True)
        if self.full is None:self.full=torch.empty_like(w)
        x=w.index_select(0,ids)[None]
        pos=torch.tensor([[t for k in ks for t in range(k)]],device='cuda')
        c,s=base.model.rotary_emb(x,pos)
        op=self.sweep(ks,c[:,None],s[:,None],self.group)
        tape=[]
        for p,u in self.layers:
            x,ctx=op.propagate(x,p,u)
            tape.append(ctx)
        del ctx
        self.meter.mark('rows_forward')
        d,losses=self.outputs(net,x,ks,records,total)
        self.meter.mark('supervision')
        for p,u in reversed(self.layers):
            d,terms=op.transpose(d,p,u,tape.pop())
            for v,(a,b) in zip(p,terms):
                self.pairs[v].extend(zip(a.contiguous().split(ks,1),b.contiguous().split(ks,1)))
        del terms
        self.meter.mark('cotangents')
        plan=torch.tensor([record(bag,*p.shape) for p,bag in self.pairs.items()],device='cuda',dtype=torch.int64)
        for row,(p,bag) in zip(plan.unbind(),self.pairs.items()):
            assert p.grad is None
            p.grad=direct(row,*p.shape,64,64)
            bag.clear()
        self.meter.mark('products')
        grad=None
        for g,keys in zip(d.split(ks,1),inv.split(ks)):
            part=torch.ops.aten.embedding_dense_backward(g,keys[None],unique.numel(),-1,False)
            if grad is None:grad=part
            else:grad.add_(part)
        w.grad=self.full.zero_().index_copy_(0,unique,grad)
        value=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        self.commit(opt)
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return dict(seconds=perf_counter()-start,lr=lr,next_lr=opt.param_groups[0]['lr'],input_tokens=ids.numel(),
            supervised=total,rows=unique.numel(),norm=float(value),losses=[float(v) for v in losses],
            allocated=[torch.cuda.max_memory_allocated()],reserved=[torch.cuda.max_memory_reserved()])
