import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('NotoSansKR-Regular.ttf')
plt.rcParams.update({'font.family':'Noto Sans KR','axes.unicode_minus':False,'font.size':10,
  'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.3})
T=json.load(open('t32.json'))['rows']; F=json.load(open('t4.json'))['rows']
K='KAI';R='KAI (rollout fine-tuned)';C='multi-scale core (64/128/192) alone';B='++ blend';D='fine-tuned KAI damped to climatology';CL='climatology';P='persistence'
L=[1,3,5,7,10]
units={'z500':'m²/s²','t850':'K','u850':'m/s','t2m':'K','msl':'hPa'}
g=lambda a,b:100*(1-np.array(a)/np.array(b))
def rmse_panel(ax,v,legend=False):
    t=T[v]
    ax.plot(L,t[P],':',c='#888',label='지속성')
    ax.plot(L,t[CL],'--',c='#aaa',label='기후값')
    ax.plot(L,F[v]['KAI'],'-',c='#bbb',lw=1.5,label='KAI (4년 학습)')
    ax.plot(L,t[K],'-o',c='#222',ms=4,label='KAI (32년)')
    ax.plot(L,t[D],'--s',c='#e08a00',ms=4,label='미세조정 KAI 감쇠 대조 (32년)')
    ax.plot(L,t[C],'-^',c='#2a9d55',ms=4,label='core 단독 (32년)')
    ax.plot(L,t[B],'-o',c='#1f5fd1',lw=2.4,ms=5,label='++ blend (32년)')
    top=max(max(t[K]),max(t[CL]),max(F[v]['KAI']))*1.12
    ax.set_ylim(0,top); ax.set_xticks(L)
    ax.set_title(f'{v} RMSE ({units[v]})',fontsize=11,loc='left')
    ax.set_xlabel('선행 (일)')
    if legend: ax.legend(fontsize=8,loc='upper left',frameon=False)
fig,axs=plt.subplots(2,2,figsize=(10,7.4))
for ax,v,lg in zip(axs.flat,['z500','t850','u850','t2m'],[1,0,0,0]): rmse_panel(ax,v,lg)
fig.suptitle('그림 1. 변수별 RMSE vs 선행 (테스트 2017, IC 119개, 1.5° 일평균; 낮을수록 좋음)',fontsize=12,x=0.01,ha='left')
fig.tight_layout(); fig.savefig('fig1_rmse.png',dpi=170)

cols={'z500':'#1f5fd1','t850':'#d1495b','u850':'#2a9d55','t2m':'#e08a00','msl':'#6c4ab6'}
fig,axs=plt.subplots(2,2,figsize=(10,7.4))
rmse_panel(axs[0,0],'msl'); axs[0,0].set_title('msl RMSE (hPa)',fontsize=11,loc='left')
def gp(ax,fn,title,extra=None):
    for v in units: ax.plot(L,fn(T[v]),'-o',ms=4,c=cols[v],label=v)
    if extra is not None: ax.plot(L,extra,'-',c='k',lw=2.2,label='64채널 평균')
    ax.axhline(0,c='k',lw=.8); ax.set_xticks(L); ax.set_xlabel('선행 (일)'); ax.set_ylabel('RMSE 이득 (%, + = 좋아짐)')
    ax.set_title(title,fontsize=11,loc='left')
gp(axs[0,1],lambda t:g(t[B],t[K]),'++ blend vs 원본 KAI'); axs[0,1].legend(fontsize=8,frameon=False,ncol=2)
gp(axs[1,0],lambda t:g(t[B],t[D]),'++ blend vs 감쇠 대조 (KAI를 기후값 쪽으로 줄이기만 한 것)',np.array([5.8,3.2,3.4,3.4,2.1])); axs[1,0].legend(fontsize=8,frameon=False,ncol=2)
gp(axs[1,1],lambda t:g(t[C],t[D]),'core 단독 vs 감쇠 대조',np.array([-29.0,-25.1,-15.4,-8.6,-5.2]))
fig.suptitle('그림 2. msl RMSE와 대조별 이득 (32년 학습)',fontsize=12,x=0.01,ha='left')
fig.tight_layout(); fig.savefig('fig2_gain.png',dpi=170)

fig,axs=plt.subplots(1,2,figsize=(10,3.9))
for v in units: axs[0].plot(L,g(T[v][K],F[v]['KAI']),'-o',ms=4,c=cols[v],label=v)
axs[0].set_title('KAI: 32년 학습 vs 4년 학습 (RMSE 이득 %)',fontsize=11,loc='left'); axs[0].set_xticks(L); axs[0].set_xlabel('선행 (일)'); axs[0].legend(fontsize=8,frameon=False); axs[0].set_ylim(0,45)
L4=[1,3,5,10]
n={'KAI':([.126,.242,.364,.571],[.096,.191,.301,.542]),'core 단독':([.167,.295,.392,.550],[.131,.236,.330,.479]),'++ blend':([.121,.228,.328,.480],[.096,.183,.277,.448])}
cc={'KAI':'#222','core 단독':'#2a9d55','++ blend':'#1f5fd1'}
for k,(a,b) in n.items():
    axs[1].plot(L4,a,'--',c=cc[k],alpha=.6,lw=1.4); axs[1].plot(L4,b,'-o',c=cc[k],ms=4,label=k)
axs[1].plot([],[],'--',c='#666',label='점선 = 4년 학습'); axs[1].set_xticks(L4); axs[1].set_xlabel('선행 (일)')
axs[1].set_title('65채널 nRMSE: 4년(점선) vs 32년(실선)',fontsize=11,loc='left'); axs[1].legend(fontsize=8,frameon=False)
fig.suptitle('그림 3. 학습 연도 4년 → 32년',fontsize=12,x=0.01,ha='left')
fig.tight_layout(); fig.savefig('fig3_years.png',dpi=170)
