import re,json,sys
def parse(path):
    L=open(path).read().split('\n')
    # section 1 table
    i=[k for k,l in enumerate(L) if l.startswith('## 1.')][0]
    hdr=None; rows={}
    for l in L[i+1:]:
        if l.startswith('## '): break
        if not l.startswith('|'): continue
        c=[x.strip() for x in l.strip('|').split('|')]
        if c[0]=='변수': hdr=c; continue
        if set(c[0])<=set('-'): continue
        rows[c[0]]={hdr[j]:[float(v) for v in c[j].split(' / ')] for j in range(2,len(c))}
    return hdr[2:],rows
if __name__=='__main__':
    h,r=parse(sys.argv[1]); json.dump({'models':h,'rows':r},open(sys.argv[2],'w'),ensure_ascii=False)
    print(h); print(len(r))
