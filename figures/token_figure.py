"""Colour each token of one held-out story by its "angry" score. Usage: python token_figure.py path/to/extras.json"""
import json, sys, textwrap
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
d=json.load(open(sys.argv[1]));s=next(x for x in d["stories"] if x["src_id"]==5751);k=d["emotions"].index("angry")
toks=s["tokens"][1:];val=[r[k] for r in s["scores"]][1:]          # skip the start-of-text token
cm=LinearSegmentedColormap.from_list("o",["#ffffff","#f6c9ae","#d9622b"]);norm=Normalize(0,175)
fig=plt.figure(figsize=(8.6,4.0));ax=fig.add_axes([0,.17,1,.83]);ax.set(xlim=(0,860),ylim=(332,0));ax.axis("off")
rd=fig.canvas.get_renderer();inv=ax.transData.inverted()
def width(t):
    f=lambda q:ax.transData.inverted().get_matrix()[0,0]*rd.get_text_width_height_descent(q,prop,False)[0]
    return f(t+"|")-f("|")
from matplotlib.font_manager import FontProperties
prop=FontProperties(size=12.5)
words=[]                                                         # group tokens into words so lines break between words
for t,v in zip(toks,val):
    if t.startswith((" ","\n")) or not words or words[-1][-1][0].endswith("\n"): words.append([])
    words[-1].append((t,v))
x,y,H=18,30,27
for w in words:
    if x+sum(width(t.strip("\n")) for t,_ in w)>842: x,y=18,y+H
    for t,v in w:
        q=t.replace("\n","")
        if x==18: q=q.lstrip(" ")
        if q:
            W=width(q);ax.add_patch(plt.Rectangle((x,y-16),W,22,color=cm(norm(v)),lw=0));ax.text(x,y,q,fontproperties=prop,color="#222222",va="baseline");x+=W
        if "\n" in t: x,y=18,y+H*1.45
cb=fig.add_axes([.3,.14,.4,.028]);c=fig.colorbar(plt.cm.ScalarMappable(norm,cm),cax=cb,orientation="horizontal",ticks=[0,50,100,150])
c.outline.set_visible(False);c.set_label('"angry" score (zero or below is white)',fontsize=10);cb.tick_params(labelsize=9)
fig.savefig(Path(__file__).parent/"assets/tokens.png",dpi=200);print("last line y",y)
