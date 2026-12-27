# bitwise comparison of two "exact" runs; missing data is INCONCLUSIVE, never PASS
import json,sys,re
def load(n): return {(d["kind"],str(d["prompt"])):d for d in map(json.loads,open(n+".jsonl"))}
def compare(A,B,want=None):
    want=want or {("exact",k) for k in ("1","5","2","3","4","L","w")}|{("decode",str(i)) for i in range(4)}
    if not want<=set(A) or not want<=set(B): return "INCONCLUSIVE",["missing records"]
    bad=[]
    for k in sorted(want):
        a,b=A[k],B[k]
        if a["prompt_n"]!=b["prompt_n"] or not a["probs"] or len(a["probs"])!=a["gen_n"] or len(b["probs"])!=b["gen_n"]: return "INCONCLUSIVE",[f"{k} incomplete {a['gen_n']} {len(a['probs'])} {b['gen_n']} {len(b['probs'])}"]
        sig=lambda p:(p["id"],p["logprob"],tuple((t["id"],t["logprob"]) for t in p["top_logprobs"]))
        i=next((i for i,(x,y) in enumerate(zip(a["probs"],b["probs"])) if sig(x)!=sig(y)),None)
        if i is not None or a["text"]!=b["text"] or a["gen_n"]!=b["gen_n"]:
            j=next((j for j,(x,y) in enumerate(zip(a["probs"],b["probs"])) if x["id"]!=y["id"]),None)
            bad.append(f"{k} first differing record {i}, first differing token {j}, of {a['gen_n']}")
    return ("FAIL" if bad else "PASS"),bad
if __name__=="__main__":
    a,b=sys.argv[1:3]; W=None
    if len(sys.argv)>3:
        W={("exact",k) for k in "124"}|{(k,str(i)) for k in ("decode","again") for i in range(4)}
        for n in (a,b):
            D=load(n); one={k:v for k,v in D.items() if k[0]=="decode"}; two={("decode",k[1]):v for k,v in D.items() if k[0]=="again"}
            print(n,"repeats itself:",*compare(one,two,{("decode",str(i)) for i in range(4)}))
    v,why=compare(load(a),load(b),W)
    for n in (a,b):
        L=open(n+".log",errors="replace").read(); on="[K31-Strata EXACT-SUM] fixed-point expert sum on" in L; cl="those sums are clamped" in L
        print(n,"exact mode on",on,"clamped",cl)
        if not on: v="INCONCLUSIVE"
        elif cl and v=="PASS": v="FAIL"
    print(v,*why,sep="\n  ")
