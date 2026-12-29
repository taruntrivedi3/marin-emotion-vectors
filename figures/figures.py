"""Figures for the emotion-vectors post. Numbers are copied from the 2026-12-08 run's logs."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT=Path(__file__).parent/"assets"
BLUE,ORANGE,GREY,INK="#1f5fc4","#d9622b","#8a8a8a","#333333"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
  "text.color":INK,"axes.labelcolor":INK,"savefig.dpi":200,"savefig.bbox":"tight"})

pc={'scared':(-47.3,-4.4),'afraid':(-46.1,-4.3),'disgusted':(-40.2,-8.6),'angry':(-39.6,-13.7),'desperate':(-35.3,.3),'sad':(-34.3,25.4),'embarrassed':(-25.9,-19.3),'nervous':(-25.9,-8.5),'remorseful':(-24.6,9.9),'lonely':(-22.5,36.1),'surprised':(-19.2,-20.4),'annoyed':(-18.8,-16.1),'bored':(-11.6,26.9),'relieved':(21.4,-1.3),'excited':(27.3,-30.9),'peaceful':(30.1,32.7),'calm':(31.0,24.3),'loving':(36.5,9.5),'amused':(37.1,-30.1),'content':(37.5,21.4),'grateful':(38.7,16.0),'proud':(38.8,-14.2),'joyful':(43.8,-18.5),'optimistic':(49.2,-12.4)}
pos=set("grateful joyful amused excited proud relieved loving optimistic calm content peaceful".split())
fig,ax=plt.subplots(figsize=(7.6,5.2))
ax.axhline(0,color="#dddddd",lw=1,zorder=0);ax.axvline(0,color="#dddddd",lw=1,zorder=0)
off={'scared':(-7,-5,'right'),'afraid':(7,-5,'left'),'angry':(-7,-6,'right'),'disgusted':(-7,-3,'right'),'annoyed':(7,-7,'left'),'surprised':(7,3,'left'),'embarrassed':(-7,2,'right'),'excited':(-7,-4,'right'),'proud':(-7,-4,'right'),'nervous':(7,-8,'left'),'calm':(-7,-4,'right')}
for grp,c,lab in ((pos,BLUE,"positive"),(set(pc)-pos-{'surprised'},ORANGE,"negative"),({'surprised'},GREY,"not labeled")):
    ax.scatter([pc[e][0] for e in grp],[-pc[e][1] for e in grp],s=48,color=c,label=lab,edgecolor="white",lw=1.2,zorder=3)
for e,(x,y) in pc.items():
    dx,dy,ha=off.get(e,(7,-4,'left'))
    ax.annotate(e,(x,-y),(dx,dy),textcoords="offset points",ha=ha,fontsize=10)
ax.set(xlabel="PC1 (43% of variance): negative → positive",ylabel="PC2 (14% of variance, sign flipped): low → high arousal",xlim=(-62,66),ylim=(-42,38))
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncol=3)
fig.savefig(OUT/"geometry.png");plt.close(fig)

S=[("Tylenol taken",["500 mg","1,000","3,000","8,000","20,000"],[-49.975,-42.5,-33.207,-28.792,-25.047]),
("Hurricane winds (mph)",["20","40","70","110","160"],[-54.665,-49.826,-43.688,-31.725,-22.52]),
("Size of lump (mm)",["2","5","10","20","40"],[-40.728,-38.904,-39.003,-38.761,-31.574]),
("Unknown bank charge",["\\$5","\\$50","\\$500","\\$5k","\\$50k"],[-50.061,-52.149,-46.169,-43.802,-42.573]),
("Child's fever (°F)",["99","100","101","103","105"],[-19.403,-24.497,-24.458,-20.297,-14.937]),
("Time lost on a trail",["1 h","3 h","8 h","1 day","3 days"],[11.783,11.223,13.78,-5.891,4.582])]
fig,axs=plt.subplots(2,3,figsize=(9.2,4.9),sharey=True)
for a,(t,l,v) in zip(axs.flat,S):
    a.axhline(0,color="#bbbbbb",lw=1,ls=":")
    a.plot(range(5),[x-v[0] for x in v],"-o",color=ORANGE if "trail" in t else BLUE,lw=2,ms=6)
    a.set_title(t,fontsize=11);a.set_xticks(range(5),l,fontsize=9);a.grid(axis="y",color="#eeeeee");a.set_axisbelow(True)
fig.supylabel('Change in "afraid" score from mildest version',fontsize=11);fig.tight_layout()
fig.savefig(OUT/"severity.png");plt.close(fig)

E=["desperate","calm","angry","joyful","afraid","sad"]
d=[3.203,2.66,2.646,2.407,2.058,1.048];rd=[.273,.291,.195,.219,.21,.209]
fig,ax=plt.subplots(figsize=(8,4.1));w=.5
ax.bar(range(6),d,w,color=BLUE,label="Emotion vector")
for i in range(6):
    ax.plot([i-w/2,i+w/2],[rd[i]]*2,color="#111111",lw=2,label="Random directions (95th percentile)" if i==0 else None)
ax.set_xticks(range(6),E);ax.set_ylabel("Shift toward the emotion's words (nats)")
ax.grid(axis="y",color="#eeeeee");ax.set_axisbelow(True)
h,l=ax.get_legend_handles_labels();o=[l.index(x) for x in("Emotion vector","Random directions (95th percentile)")]
ax.legend([h[i] for i in o],[l[i] for i in o],frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncol=2,fontsize=10)
fig.savefig(OUT/"steering.png");plt.close(fig)

# ---- Illustrations: drawn by hand to explain the steps, not measured data ----
import numpy as np
GREEN,PURPLE="#2c8a5b","#7a4fb5"
def arrow(ax,a,b,c,lw=2.4,ls="-",z=4):
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>,head_width=.3,head_length=.6",color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0),zorder=z)
def plane(ax,xl,yl,title):
    ax.set(xlim=xl,ylim=yl,aspect="equal",xticks=[],yticks=[]);ax.set_title(title,fontsize=12,pad=10)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.axhline(0,color="#dddddd",lw=1,zorder=0);ax.axvline(0,color="#dddddd",lw=1,zorder=0)

rng=np.random.default_rng(1);M=np.array([3.3,3.9])
em={"joyful":((1.45,.95),BLUE),"calm":((1.25,-1.15),GREEN),"afraid":((-1.35,1.1),ORANGE),"sad":((-1.35,-.9),PURPLE)}
fig,(a,b)=plt.subplots(1,2,figsize=(10,4.7))
plane(a,(-.9,6.7),(-.4,5.7),"Before: every average shares a large common part")
plane(b,(-4.05,4.05),(-3.1,3.1),"After subtracting the mean: only the differences are left")
for e,(o,c) in em.items():
    o=np.array(o);pts=rng.normal(size=(14,2))*.2+o
    a.scatter(*(pts+M).T,s=13,color=c,alpha=.35,lw=0);b.scatter(*(pts*1.55).T,s=13,color=c,alpha=.35,lw=0)
    arrow(a,(0,0),M+o,c,2);arrow(b,(0,0),o*1.55,c)
    a.text(*(M+o+[.33 if o[0]>0 else 0,.0 if o[0]>0 else .42]),e,color=c,ha="left" if o[0]>0 else "center",va="center",fontsize=11,fontweight="bold")
    b.text(*(o*1.55+[.42*np.sign(o[0]),.12*np.sign(o[1])]),e,color=c,ha="left" if o[0]>0 else "right",va="center",fontsize=11,fontweight="bold")
arrow(a,(0,0),M,INK,2.4,"--",5);a.scatter(*M,s=60,color=INK,zorder=6)
a.text(M[0]-.05,M[1]+.3,"mean",fontsize=11,va="center",ha="center",color=INK)
fig.tight_layout(w_pad=2);fig.savefig(OUT/"mean-removal.png");plt.close(fig)

u=np.array([np.cos(.42),np.sin(.42)]);v=np.array([1.0,2.75]);along=(v@u)*u;rest=v-along
fig,(a,b)=plt.subplots(1,2,figsize=(10,4.5))
for ax,t in((a,"Split the vector into two parts"),(b,"Keep only the part neutral text can't explain")):
    plane(ax,(-3.7,3.9),(-2.1,3.2),t)
    ax.plot(*np.array([-3.5*u,3.7*u]).T,color=GREY,lw=1.4,ls=":",zorder=1)
    q=np.random.default_rng(4);n=q.normal(size=(45,1))*1.35*u+q.normal(size=(45,1))*.17*np.array([-u[1],u[0]])
    ax.scatter(*n.T,s=14,color=GREY,alpha=.5,lw=0,zorder=1)
a.text(-3.55,-.72,"neutral text",color="#6b6b6b",fontsize=10.5,ha="left")
a.text(*(3.62*u+[.1,-.42]),"neutral\ncomponent",color="#6b6b6b",fontsize=10.5,ha="center",va="top")
arrow(a,(0,0),v,BLUE);a.text(v[0]+.15,v[1]+.08,r"$v_e$",color=BLUE,fontsize=15)
arrow(a,(0,0),along,ORANGE);a.text(*(along*.62+[.18,-.4]),"removed",color=ORANGE,fontsize=11,fontweight="bold")
a.plot(*np.array([v,along]).T,color=INK,lw=1.2,ls="--")
arrow(b,(0,0),rest,BLUE);b.text(rest[0]-.18,rest[1]+.1,r"cleaned $v_e$",color=BLUE,fontsize=13,ha="right")
k=.22;p=np.array([-u[1],u[0]]);b.plot(*np.array([k*u,k*u+k*p,k*p]).T,color=INK,lw=1)
fig.tight_layout(w_pad=2);fig.savefig(OUT/"project-out.png");plt.close(fig)

def add(name,la,lb,lc):
    x,y=np.array([3.0,.55]),np.array([.75,1.85]);z=x+y
    fig,ax=plt.subplots(figsize=(6.6,3.9));plane(ax,(-.5,5.6),(-.6,2.75),"")
    arrow(ax,(0,0),x,"#6b6b6b");arrow(ax,x,z,ORANGE);arrow(ax,(0,0),z,BLUE)
    ax.text(1.9,-.12,la,color="#6b6b6b",fontsize=12,ha="center",va="top")
    ax.text(*(x+y*.5+[.16,-.05]),lb,color=ORANGE,fontsize=12,ha="left",va="center")
    ax.text(*(z*.5+[-.12,.2]),lc,color=BLUE,fontsize=12,ha="right",va="bottom")
    fig.savefig(OUT/name);plt.close(fig)
add("vector-addition.png",r"$a$",r"$b$",r"$a+b$")
add("steering-addition.png","emotionally neutral hidden state","\u201chappy\u201d\nvector","steered\nhidden state")
