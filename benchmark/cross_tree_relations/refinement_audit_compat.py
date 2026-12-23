"""Supply an unavailable log-only attribute without changing native decisions."""
import ast
import inspect
import numpy as np

def install(driver):
    native=driver.refiner.refine_event
    if getattr(native,'logging_compatibility_only',False):return
    tree=ast.parse(inspect.getsource(native))
    accesses=[n for n in ast.walk(tree) if isinstance(n,ast.Attribute) and n.attr=='receiver_tau_start']
    assert len(accesses)==1,'Re-audit native field usage before applying compatibility wrapper'
    text=inspect.getsource(native)
    assert '"receiver_tau_start_true_scale": float(event.receiver_tau_start)' in text
    def compatible(*args,**kwargs):
        event=args[5] if len(args)>5 else kwargs['event']
        missing=not hasattr(event,'receiver_tau_start')
        if missing:event.receiver_tau_start=np.nan
        edges,trials,audit=native(*args,**kwargs)
        if missing and 'receiver_tau_start_true_scale' in audit:
            audit['receiver_tau_start_true_scale']=None
            audit['receiver_tau_start_status']='NOT_SUPPLIED_LOG_ONLY; no decision uses this field'
        return edges,trials,audit
    compatible.logging_compatibility_only=True
    driver.refiner.refine_event=compatible
