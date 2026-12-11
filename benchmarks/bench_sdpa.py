"""Session 34: synchronized wall-clock benchmarks; persistent scratch is
shared only by sequential custom/hybrid calls, never concurrent calls."""
import argparse
import ctypes as C
import itertools
import math
from pathlib import Path
import statistics
import time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("N", type=int)
ap.add_argument("D", type=int)
ap.add_argument("H", type=int)
ap.add_argument("reps", type=int, nargs="?", default=60)
ap.add_argument("--lib", required=True)
ap.add_argument("--old-lib")
ap.add_argument("--group", choices=["all","allocated","persistent"], default="all")
ap.add_argument("--profile", choices=["custom_alloc","custom_reuse","hybrid_alloc","hybrid_reuse","old_custom","old_hybrid","pytorch","pytorch_sdpa"])
ap.add_argument("--validate-only", action="store_true")
args = ap.parse_args()
N,D,H,reps = args.N,args.D,args.H,args.reps
assert min(N,D,H,reps)>0 and D%H==0
dh=D//H
torch.manual_seed(12345)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision("highest")
device=torch.device("cuda:0")
torch.cuda.set_device(device)
X=torch.empty(N,D,device=device).uniform_(-.5,.5)
weights=[torch.empty(D,D,device=device).uniform_(-.2,.2) for _ in range(4)]
WQ,WK,WV,WO=weights
Y=torch.empty_like(X)
ptrs=[t.data_ptr() for t in [X,*weights,Y]]
sync=torch.cuda.synchronize
sync()

def check(status):
    if status != 0:
        raise RuntimeError(f"CUDA/bridge status {status}")

def load(path):
    return C.CDLL(str(Path(path).resolve()), mode=C.RTLD_LOCAL)

lib=load(args.lib)
lib.s34_init.argtypes=[]
lib.s34_init.restype=C.c_int
lib.s34_close.argtypes=[]
lib.s34_close.restype=C.c_int
lib.s34_create.argtypes=[C.c_int]*3
lib.s34_create.restype=C.c_void_p
lib.s34_destroy.argtypes=[C.c_void_p]
lib.s34_destroy.restype=C.c_int
lib.s34_run.argtypes=[C.c_int]+[C.c_void_p]*6+[C.c_int]*3+[C.c_void_p]
lib.s34_run.restype=C.c_int

old=None
ws=None
init_new=False
init_old=False
def reference():
    Q=(X@WQ).reshape(N,H,dh).transpose(0,1)
    K=(X@WK).reshape(N,H,dh).transpose(0,1)
    V=(X@WV).reshape(N,H,dh).transpose(0,1)
    scores=(Q@K.transpose(-1,-2))/math.sqrt(dh)
    probs=torch.softmax(scores,dim=-1)
    return (probs@V).transpose(0,1).reshape(N,D)@WO

def sdpa():
    Q=(X@WQ).reshape(N,H,dh).transpose(0,1).unsqueeze(0)
    K=(X@WK).reshape(N,H,dh).transpose(0,1).unsqueeze(0)
    V=(X@WV).reshape(N,H,dh).transpose(0,1).unsqueeze(0)

    out=torch.nn.functional.scaled_dot_product_attention(
        Q, K, V,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False
    )

    return out.squeeze(0).transpose(0,1).reshape(N,D)@WO

def new(mode):
    check(lib.s34_run(mode,*ptrs,N,D,H,ws if mode in (1,3) else None))
    return Y

def previous(name):
    check(getattr(old,name)(*ptrs,N,D,H))
    return Y

funcs={}
if args.group in ("all","allocated"):
    funcs.update(custom_alloc=lambda:new(0),hybrid_alloc=lambda:new(2))
    if args.old_lib:
        funcs.update(old_custom=lambda:previous("run_custom_mha"),
                     old_hybrid=lambda:previous("run_cublas_mha"))
if args.group in ("all","persistent"):
    funcs.update(custom_reuse=lambda:new(1),hybrid_reuse=lambda:new(3))
funcs["pytorch"]=reference
funcs["pytorch_sdpa"]=sdpa
if args.profile:
    if args.profile not in funcs:
        ap.error("profile method is not available for this group / library")
    funcs={args.profile:funcs[args.profile]}

try:
    if any(k.startswith(("custom_","hybrid_")) for k in funcs):
        check(lib.s34_init())
        init_new=True
    if any(k.startswith("old_") for k in funcs):
        old=load(args.old_lib)
        for name in ("run_custom_mha","run_cublas_mha"):
            f=getattr(old,name)
            f.argtypes=[C.c_void_p]*6+[C.c_int]*3
            f.restype=C.c_int
        for name in ("init_cublas","close_cublas"):
            f=getattr(old,name)
            f.argtypes=[]
            f.restype=C.c_int
        check(old.init_cublas())
        init_old=True
    if any(k.endswith("_reuse") for k in funcs):
        ws=lib.s34_create(N,D,H)
        if not ws:
            raise RuntimeError("null workspace")
    sync()
    print(f"N={N} D={D} H={H} dh={dh} reps={reps} group={args.group}",flush=True)
    print("methods="+",".join(funcs),flush=True)

    # Two distinct inputs, then zeros, then another random input. Validate
    # persistent buffers across repeated calls, including nonzero -> zero.
    for trial in range(4):
        if trial==2:
            X.zero_()
        elif trial!=0:
            X.uniform_(-.5,.5)
        expected=reference()
        sync()
        for name,fn in funcs.items():
            if name=="pytorch":
                continue
            for repeat in range(2):
                Y.fill_(float("nan"))
                actual=fn()
                sync()
                diff=(actual-expected).abs()
                denom=torch.maximum(actual.abs(),expected.abs()).clamp_min(1e-6)
                bad=(~torch.isfinite(actual))|(~torch.isfinite(expected))|(diff>1e-3+1e-2*denom)
                failures=bad.sum().item()
                print(f"{name} trial={trial} repeat={repeat} max_abs={diff.max().item():.9g} failures={failures}/{Y.numel()}",flush=True)
                if failures:
                    raise RuntimeError("numerical validation failed")
                del actual,diff,denom,bad
        del expected
    sync()
    print("VALIDATION PASS",flush=True)

    if "pytorch_sdpa" in funcs and not args.profile:
        print("PyTorch version:",torch.__version__,flush=True)
        print("GPU:",torch.cuda.get_device_name(),flush=True)

        # Identify the dispatched backend outside timed iterations.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            result=sdpa()
            sync()

        del result

        for event in prof.key_averages():
            if "scaled_dot_product" in event.key:
                print("SDPA OP:",event.key,flush=True)


    if not args.validate_only:
        # Keep the input distribution and warmup identical across methods.
        for _ in range(5):
            for fn in funcs.values():
                fn()
                sync()
        if args.profile:
            # Use with nsys profile --capture-range=cudaProfilerApi.
            sync()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for _ in range(reps):
                    funcs[args.profile]()
                    sync()
            finally:
                sync()
                torch.cuda.cudart().cudaProfilerStop()
            print("PROFILE COMPLETE",flush=True)
        else:
            times={name:[] for name in funcs}
            names=list(funcs)
            # Rotations in both directions balance position; no factorial list.
            orders=[names[i:]+names[:i] for i in range(len(names))]
            orders += [list(reversed(o)) for o in orders]
            for i in range(reps):
                for name in orders[i%len(orders)]:
                    sync()
                    start=time.perf_counter()
                    result=funcs[name]()
                    sync()
                    elapsed=(time.perf_counter()-start)*1000
                    times[name].append(elapsed)
                    del result
            for name,values in times.items():
                print(f"{name}: min={min(values):.4f} ms median={statistics.median(values):.4f} ms max={max(values):.4f} ms",flush=True)
            print("BENCHMARK COMPLETE",flush=True)
finally:
    sync()
    if ws:
        check(lib.s34_destroy(ws))
    if init_old:
        check(old.close_cublas())
    if init_new:
        check(lib.s34_close())
