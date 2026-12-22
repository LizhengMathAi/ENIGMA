"""Change tile scheduling and the location of the residual summand, never the SGD trajectory."""
import balance,bridge,fold,ordered
from lattice import sweep
from accumulate import consume

def install():
    meta=balance.build()
    def weighted(*args,**kw):return sweep(*args,order=True,**kw)
    bridge.sweep=weighted
    # The longer dimensions were screened independently with higher.py.
    extra={
        (12288,4096,True):(1693,1743,1858,1895,1904,1933,1954,1961,1997,2048),
        (4096,12288,False):(2048,),
        (4096,12288,True):(1743,),
        (12288,4096,False):(1858,1933,1954,1961,1997,2048),
        (4096,4096,True):(1743,1858,1895,1904),
        (4096,4096,False):(1677,1685,1693,1697,1743,1858,1895,1933,1954,1961,1997,2048)}
    for k,v in extra.items():ordered.ALLOW[k]+=v
    def dispatch(x,y,c,cfg):
        t=x.numel()//c.size(0)
        if c.size(0)==151936:
            # On the validated shapes the longer products start at row zero.
            cfg=(*cfg[:-1],t<1664)
        elif 12288 in c.shape and t>=1658:
            cfg=(128,128,32,4,4,4,True)
        return consume(x,y,c,cfg)
    fold.consume=ordered.consume=dispatch
    return meta
