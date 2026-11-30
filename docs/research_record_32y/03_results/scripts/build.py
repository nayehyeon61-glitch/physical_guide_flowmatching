import json, numpy as np, base64
T=json.load(open('t32.json'))['rows']; F=json.load(open('t4.json'))['rows']
K='KAI';R='KAI (rollout fine-tuned)';C='multi-scale core (64/128/192) alone';B='++ blend';D='fine-tuned KAI damped to climatology';CL='climatology';P='persistence'
V=['z500','t850','u850','t2m','msl']; U={'z500':'m²/s²','t850':'K','u850':'m/s','t2m':'K','msl':'hPa'}
g=lambda a,b:100*(1-np.array(a)/np.array(b))
def fv(x): return f'{x:#.3g}' if x<100 else f'{x:.0f}'
def gc(x):
    cls='pos' if x>0.05 else ('neg' if x<-0.05 else '')
    return f'<td class="{cls}">{x:+.1f}</td>'
def img(f): return 'data:image/png;base64,'+base64.b64encode(open(f,'rb').read()).decode()
# RMSE table
rows=''
for v in V:
    t=T[v]
    models=[('지속성',t[P]),('기후값',t[CL]),('KAI (4년)',F[v]['KAI']),('KAI (32년)',t[K]),('감쇠 대조',t[D]),('core 단독',t[C]),('<b>++ blend</b>',t[B])]
    for j,(n,a) in enumerate(models):
        first=f'<td rowspan="7" class="var">{v}<br><span class="u">{U[v]}</span></td>' if j==0 else ''
        rows+=f'<tr>{first}<td class="m">{n}</td>'+''.join(f'<td>{fv(x)}</td>' for x in a)+'</tr>'
rmse_tbl=rows
rows=''
for v in V:
    t=T[v]
    pairs=[('++ blend vs KAI',g(t[B],t[K])),('++ blend vs 감쇠 대조',g(t[B],t[D])),('core 단독 vs KAI',g(t[C],t[K])),('core 단독 vs 감쇠 대조',g(t[C],t[D])),('KAI 32년 vs 4년',g(t[K],F[v]['KAI']))]
    for j,(n,a) in enumerate(pairs):
        first=f'<td rowspan="5" class="var">{v}</td>' if j==0 else ''
        rows+=f'<tr>{first}<td class="m">{n}</td>'+''.join(gc(x) for x in a)+'</tr>'
gain_tbl=rows
clim=''
for v in V:
    t=T[v]
    clim+=f'<tr><td class="var">{v}</td>'+gc(g(t[K],t[CL])[4])+gc(g(t[D],t[CL])[4])+gc(g(t[C],t[CL])[4])+gc(g(t[B],t[CL])[4])+'</tr>'
html=open('tmpl.html').read()
for k,v in {'%RMSE%':rmse_tbl,'%GAIN%':gain_tbl,'%CLIM%':clim,'%F1%':img('fig1_rmse.png'),'%F2%':img('fig2_gain.png'),'%F3%':img('fig3_years.png'),'%A1%':img('all1_heatmap_numbered.png'),'%A9%':img('all9_skill_summary.png'),'%FONT%':'file://'+__import__('os').path.abspath('NotoSansKR-Regular.ttf'),'%FONTB%':'file://'+__import__('os').path.abspath('NotoSansKR-Bold.ttf')}.items():
    html=html.replace(k,v)
open('report.html','w').write(html)
