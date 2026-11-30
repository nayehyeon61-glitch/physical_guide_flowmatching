import json
T=json.load(open('t32.json'))['rows']; F=json.load(open('t4.json'))['rows']
K='KAI';R='KAI (rollout fine-tuned)';C='multi-scale core (64/128/192) alone';B='++ blend';D='fine-tuned KAI damped to climatology';CL='climatology';P='persistence'
g=lambda a,b:[100*(1-x/y) for x,y in zip(a,b)]
f=lambda v:' / '.join(f'{x:+.1f}' for x in v)
V=['z500','t850','u850','t2m','msl']
for v in V:
    t=T[v]
    print(v,'B vs K',f(g(t[B],t[K])),'| B vs R',f(g(t[B],t[R])),'| B vs D',f(g(t[B],t[D])),'| C vs K',f(g(t[C],t[K])),'| C vs D',f(g(t[C],t[D])),'| D vs K',f(g(t[D],t[K])))
    print('   K32 vs K4',f(g(t[K],F[v]['KAI'])),'| B32 vs bestloop4',f(g(t[B],F[v]['fine-tuned KAI + core + loop'])),'| vs clim B',f(g(t[B],t[CL])),'K',f(g(t[K],t[CL])),'C',f(g(t[C],t[CL])))
# section-2 parse for channel means
L=open('../variable_table_pp.md').read().split('\n')
i=[k for k,l in enumerate(L) if l.startswith('## 2.')][0]
hdr=None;G={}
for l in L[i+1:]:
    if l.startswith('## '):break
    if not l.startswith('|'):continue
    c=[x.strip() for x in l.strip('|').split('|')]
    if c[0]=='변수':hdr=c;continue
    if set(c[0])<=set('-'):continue
    G[c[0]]={hdr[j]:[float(x) for x in c[j].split(' / ')] for j in range(1,len(c))}
import numpy as np
chs=[c for c in G if c not in('q50',)]
def m(fn):return np.mean([fn(G[c]) for c in chs],0)
bd=m(lambda r:100*(1-(1-np.array(r[B])/100)/(1-np.array(r[D])/100)))
cd=m(lambda r:100*(1-(1-np.array(r[C])/100)/(1-np.array(r[D])/100)))
dr=m(lambda r:np.array(r[D]))
br=m(lambda r:np.array(r[B]))
print('channels',len(chs))
print('mean B vs D',f(bd),'\nmean C vs D',f(cd),'\nmean D vs R',f(dr),'\nmean B vs R',f(br))
nb=sum((100*(1-(1-np.array(G[c][B])/100)/(1-np.array(G[c][D])/100))>0).sum() for c in chs)
nw=sum((100*(1-(1-np.array(G[c][B])/100)/(1-np.array(G[c][D])/100))<0).sum() for c in chs)
print('cells B better than D',nb,'worse',nw,'of',len(chs)*5)
for d in range(5):
    w=[c for c in chs if 100*(1-(1-G[c][B][d]/100)/(1-G[c][D][d]/100))<0]
    print(d,len(w),w[:20])
