#!/usr/bin/env python3
"""Zero-shot LLM-judge baseline (R2-MC7). Runs ON THE GPU SERVER against the local vLLM server.
  python3 llm_judge.py --base http://127.0.0.1:8100/v1 --model qwen3.8 [--key-file PATH]
Reads judge_items.jsonl, asks each pair in BOTH orders, records the first-token probabilities of
A / B / C(tie). Writes judge_out.jsonl (resumable: finished items are skipped). Stdlib only."""
import argparse, json, math, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
ap=argparse.ArgumentParser(); ap.add_argument("--base",default="http://127.0.0.1:8100/v1"); ap.add_argument("--model",default="qwen3.8")
ap.add_argument("--key-file",default=""); ap.add_argument("--workers",type=int,default=16); a=ap.parse_args()
KEY=open(a.key_file).read().strip() if a.key_file and os.path.exists(a.key_file) else ""
SYS=("You are an impartial judge of chatbot responses. Two different assistants answered the same "
     "user conversation. Decide which answer a typical human user would prefer.")
def prompt(x,y):
    return (f"[Conversation with Assistant 1]\n{x}\n\n[Conversation with Assistant 2]\n{y}\n\n"
            "Which assistant's answer would a typical user prefer? Reply with exactly one letter: "
            "A if Assistant 1 is better, B if Assistant 2 is better, C if they are about equally good.")
def ask(x,y):
    body={"model":a.model,"messages":[{"role":"system","content":SYS},{"role":"user","content":prompt(x,y)}],
          "max_tokens":1,"temperature":0,"logprobs":True,"top_logprobs":20,
          "chat_template_kwargs":{"enable_thinking":False}}
    req=urllib.request.Request(a.base+"/chat/completions",data=json.dumps(body).encode(),
        headers={"Content-Type":"application/json",**({"Authorization":"Bearer "+KEY} if KEY else {})})
    for attempt in range(6):
        try:
            r=json.load(urllib.request.urlopen(req,timeout=600)); break
        except Exception as e:
            if attempt==5: raise
            time.sleep(5*(attempt+1))
    lp={"A":-1e9,"B":-1e9,"C":-1e9}
    for t in r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
        k=t["token"].strip().upper()
        if k in lp: lp[k]=max(lp[k],t["logprob"])
    return [lp["A"],lp["B"],lp["C"]], r["choices"][0]["message"]["content"]
items=[json.loads(l) for l in open("judge_items.jsonl")]
done=set()
if os.path.exists("judge_out.jsonl"):
    done={(d["split"],d["idx"]) for d in map(json.loads,open("judge_out.jsonl"))}
todo=[it for it in items if (it["split"],it["idx"]) not in done]
print(f"{len(items)} items, {len(done)} done, {len(todo)} to go", flush=True)
lock=threading.Lock(); out=open("judge_out.jsonl","a"); t0=time.time(); n=[0]
def work(it):
    o,ao=ask(it["A"],it["B"]); s,as_=ask(it["B"],it["A"])
    rec={"split":it["split"],"idx":it["idx"],"label":it["label"],"lp_orig":o,"lp_swap":s,"txt":[ao,as_]}
    with lock:
        out.write(json.dumps(rec)+"\n"); out.flush(); n[0]+=1
        if n[0]%100==0: print(f"{n[0]}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
with ThreadPoolExecutor(a.workers) as ex: list(ex.map(work,todo))
print("JUDGE DONE", flush=True)
