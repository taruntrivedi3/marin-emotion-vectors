"""UMAP of the 24 emotion vectors at layer 36. Usage: python umap_figure.py path/to/vectors.npz"""
import sys, warnings
from pathlib import Path
import numpy as np, umap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
BLUE,ORANGE,GREY,INK="#1f5fc4","#d9622b","#8a8a8a","#333333"
plt.rcParams.update({"font.size":11,"text.color":INK,"savefig.dpi":200,"savefig.bbox":"tight"})
z=np.load(sys.argv[1]);E=[str(e) for e in z["emotions"]];V=z["vectors"][36].astype(float)
V/=np.linalg.norm(V,axis=1,keepdims=True)
pos=set("grateful joyful amused excited proud relieved loving optimistic calm content peaceful".split())
run=lambda seed:umap.UMAP(n_neighbors=5,min_dist=.3,metric="cosine",random_state=seed).fit_transform(V)
P=np.array([e in pos for e in E])
def gap(X):  # nearest positive-to-negative distance vs. the largest nearest-neighbour step within a group
    d=np.linalg.norm(X[:,None]-X[None],axis=-1);np.fill_diagonal(d,np.inf)
    return d[P][:,~P].min(),max(d[P][:,P].min(1).max(),d[~P][:,~P].min(1).max())
if "--check" in sys.argv: print([tuple(np.round(gap(run(s)),1)) for s in range(10)])
X=run(0);p,n=X[P],X[~P]
fig,axs=plt.subplots(1,2,figsize=(10,4.4))
for ax,mask,t in((axs[0],~P,"Group 1: negative emotions and surprised"),(axs[1],P,"Group 2: positive emotions")):
    for i in np.where(mask)[0]:
        ax.scatter(*X[i],s=48,color=GREY if E[i]=="surprised" else BLUE if P[i] else ORANGE,edgecolor="white",lw=1.2,zorder=3)
        ax.annotate(E[i],X[i],(7,-4),textcoords="offset points",fontsize=10)
    lo,hi=X[mask].min(0),X[mask].max(0);w=hi-lo
    ax.set(xlim=(lo[0]-.07*w[0],hi[0]+.24*w[0]),ylim=(lo[1]-.1*w[1],hi[1]+.1*w[1]),xticks=[],yticks=[]);ax.set_title(t,fontsize=11)
    for s in ax.spines.values(): s.set_color("#cccccc")
fig.tight_layout();fig.savefig(Path(__file__).parent/"assets/umap.png")
