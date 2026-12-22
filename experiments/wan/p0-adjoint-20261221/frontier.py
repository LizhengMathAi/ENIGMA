"""Choose a prefix of long-lived leaves and move its copies across a bounded dependency window."""
from batch import Parcels,torch,clip
from contextlib import contextmanager

class Frontier(Parcels):
    def __init__(self,ps,opt,storage,keep):
        assert storage in ('prefix','ahead','host','both','hostahead','bothahead')
        self.prefetch=storage.endswith('ahead')
        self.resident=storage in ('prefix','ahead')
        self.keep=keep
        self.sent=[]
        self.ready={}
        if self.resident:
            self.ps,self.opt,self.device=ps,opt,ps[0].device
            self.evict,self.spill=True,False
            self.out=torch.cuda.Stream(device=self.device)
            self.inc=torch.cuda.Stream(device=self.device)
            self.tiles,self.groups,self.last=[],[],{}
            self.lanes=self.capacity=self.nbytes=0
        else:
            super().__init__(ps,opt,evict=True,spill=storage.startswith('both'),chunk=40,lanes=3)

    @contextmanager
    def context(self):
        self.sent.clear()
        self.ready.clear()
        self.hits=0
        self.seen=set()
        with super().context():
            yield
        self.ready.clear()

    def pack(self,x):
        # Index by the producer's position, never by attention or block names.
        if self.used>=self.keep:
            return x.detach()
        obj=super().pack(x)
        if torch.is_tensor(obj):
            return obj
        self.sent.append(obj)
        return len(self.sent)-1

    def fetch(self,i):
        tile,event=self.sent[i]
        compute=torch.cuda.current_stream()
        y=torch.empty_strided(tile.shape,tile.stride(),device=self.device,dtype=tile.dtype)
        self.inc.wait_stream(compute)
        with torch.cuda.stream(self.inc):
            self.inc.wait_event(event)
            y.copy_(tile,non_blocking=True)
            end=self.inc.record_event()
        self.ready[i]=y,end

    def unpack(self,obj):
        if torch.is_tensor(obj):
            return obj
        if not self.prefetch:
            return super().unpack(self.sent[obj])
        self.seen.add(obj)
        if obj in self.ready:
            self.hits+=1
        else:
            self.fetch(obj)
        y,end=self.ready.pop(obj)
        # A miss is legal. Never reuse another leaf's value, even when strides coincide.
        for i in (obj-1,obj-2):
            if i>=0 and i not in self.seen and i not in self.ready and len(self.ready)<2:
                self.fetch(i)
        torch.cuda.current_stream().wait_event(end)
        return y

    @torch.no_grad()
    def advance(self,ps,opt):
        if not self.resident:
            return super().advance(ps,opt)
        norm=clip.clip_grad_norm_(ps,1.,foreach=True)
        opt.step()
        return norm

    def report(self):
        return {**super().report(),'prefetched_hits':self.hits}
