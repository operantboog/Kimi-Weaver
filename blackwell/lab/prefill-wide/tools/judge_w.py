import json,sys,statistics as st
def load(n): return [json.loads(l) for l in open(n+".jsonl")]
def met(R):
    m={}
    p=[r["prompt_n"]/r["prompt_ms"]*1e3 for r in R if r["kind"]=="4096"]; m["4096 tok/s"]=st.mean(p)
    for k in ("warm","16384","turn1","turn2"): m[k+" tok/s"]=next(r["prompt_n"]/r["prompt_ms"]*1e3 for r in R if r["kind"]==k)
    D=[r for r in R if r["kind"]=="decode"]; assert len(D)==6 and len(p)==3
    T=[r["gen_n"]/r["gen_tps"] for r in D]; n=sum(r["gen_n"] for r in D)
    m["decode tok/s"]=n/sum(T); m["passes/s"]=sum(r["gen_n"]-(r["draft_acc"] or 0) for r in D)/sum(T); m["accepted/pass"]=sum(r["draft_acc"] or 0 for r in D)/sum(r["gen_n"]-(r["draft_acc"] or 0) for r in D)
    m["max swap"]=max(r["swap_kib"] for r in R); m["min free MiB"]=min(int(g.split(",")[0]) for r in R for g in r["gpu"])
    return m
a1,b1,b2,a2=[met(load(n)) for n in sys.argv[1:5]]
print(f"{'metric':16s} {'A1':>8s} {'B1':>8s} {'B2':>8s} {'A2':>8s} {'gain%':>7s} {'spread%':>8s}")
for k in a1:
    v=[x[k] for x in (a1,b1,b2,a2)]
    if k.startswith(("max","min")): print(f"{k:16s}",*(f"{x:8.0f}" for x in v)); continue
    A=(v[0]+v[3])/2; B=(v[1]+v[2])/2; sp=max(abs(v[0]-v[3])/A,abs(v[1]-v[2])/B)*100; g=(B/A-1)*100
    print(f"{k:16s}",*(f"{x:8.2f}" for x in v),f"{g:7.1f} {sp:8.1f}","GAIN" if g>max(1.8,sp) else "LOSS" if g<-1.8 else "no clear change")
