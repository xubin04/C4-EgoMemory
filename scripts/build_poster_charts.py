"""Build publication vector charts from frozen GroundVQA and EgoLifeQA results."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];FIG=ROOT/"deliverables/poster/figures"
PLUM,TEAL,BRICK,SLATE="#5B2D82","#0F766E","#B85A52","#4B5563";GRID="#E4E1E9"
def row(path,key,value):
 with path.open(encoding="utf-8-sig",newline="") as f:return next(x for x in csv.DictReader(f) if x[key]==value and x.get("group")=="All")
def main():
 d=json.loads((ROOT/"results/groundvqa/test/analysis_summary.json").read_text(encoding="utf-8"))
 prior=row(ROOT/"results/egolifeqa/jake/comparison/summary.csv","run","prior_deepseek")
 event=row(ROOT/"results/egolifeqa/jake_events/event_deepseek/metrics.csv","group","All")
 assert float(prior["accuracy_pct"])==31.4 and float(event["accuracy_pct"])==55.2
 FIG.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"pdf.fonttype":42,"ps.fonttype":42,"axes.edgecolor":"#D7D8DC","xtick.color":SLATE,"ytick.color":SLATE,"text.color":SLATE})
 models=d["models"];r={x["method"]:x for x in models["8B"]["metrics"]}
 methods=["M0","M2-text","M1","M2","M2-causal","M3-Focus-no-rerank","M3-Focus"];labels=["M0","Text","M1","M2","Active","No-RR","Focus"];vals=[100*r[m]["accuracy"] for m in methods]
 fig,ax=plt.subplots(figsize=(8.98,1.26));x=np.arange(7);colors=[PLUM,"#694087","#765397","#8467A6","#638F9A","#3B998D",TEAL];bars=ax.bar(x,np.array(vals)-35,bottom=35,width=.62,color=colors,zorder=3)
 ax.set_ylim(35,78);ax.set_yticks([40,50,60],["40%","50%","60%"]);ax.set_xticks(x,labels);ax.grid(axis="y",color=GRID,linewidth=.7,zorder=0);ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="both",length=0,pad=3)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.7,f"{v:.1f}%",ha="center",va="bottom",color=TEAL if v==vals[-1] else PLUM,fontsize=10.5,fontweight="bold")
 ax.plot([2,2,6,6],[67.8,70.5,70.5,67.8],color=TEAL,lw=1.1,clip_on=False);ax.text(4,71.6,"+6.7 pts vs. M1",ha="center",va="bottom",color=TEAL,fontsize=10.2,fontweight="bold")
 fig.text(.5,.004,"McNemar p=0.024 vs M1 (4B/30B); Focus p=0.0013 vs Text (33 fixed, 11 regressed); Break-even: 66.4 / 99.7 q/h",ha="center",va="bottom",fontsize=10.5)
 fig.subplots_adjust(left=.055,right=.99,top=.93,bottom=.30);fig.savefig(FIG/"poster_ablation.pdf",pad_inches=.015);plt.close(fig)
 err=models["8B"]["error_summary"];counts={m:err[m]["counts"] for m in ("M1","M2","M3-Focus")}
 look={m:next(x for x in models["8B"]["lookback"][m] if x["bucket"]==">120s") for m in ("M2-causal","M3-Focus")}
 qtype={n:{x["category"]:x for x in models[n]["qtype"]["M3-Focus"]} for n in ("4B","8B","30B-A3B","Gemma-3-12B")}

 fig=plt.figure(figsize=(6.69,2.68))
 left=fig.add_axes([.17,.54,.29,.27]);fig.text(.035,.94,"8B retrieval outcomes (n=150)",color=PLUM,fontsize=9.5,fontweight="bold")
 y=np.arange(3);wrong=[counts[m]["retrieved_but_wrong"] for m in ("M1","M2","M3-Focus")];correct=[counts[m]["retrieved_and_correct"] for m in ("M1","M2","M3-Focus")]
 left.barh(y+.16,wrong,.29,color=[PLUM,"#9A79B4",TEAL],label="Hit-but-wrong");left.barh(y-.16,correct,.29,color=["#B8ADC2","#D3C8DB","#82BFB5"],label="Hit-and-correct")
 left.set_yticks(y,["M1","M2","M3-Focus"]);left.invert_yaxis();left.set_xlim(0,96);left.set_xticks([0,25,50,75]);left.grid(axis="x",color=GRID,linewidth=.6);left.spines[["top","right","left"]].set_visible(False);left.tick_params(axis="both",length=0,labelsize=7.8)
 for yy,wv,cv in zip(y,wrong,correct):left.text(wv+1.5,yy+.16,str(wv),va="center",fontsize=7.2,color=TEAL if yy==2 else PLUM,fontweight="bold");left.text(cv+1.5,yy-.16,str(cv),va="center",fontsize=7.2,color=SLATE)
 left.legend(frameon=False,fontsize=6.8,ncols=2,loc="upper center",bbox_to_anchor=(.53,1.2),handlelength=1,columnspacing=.6,borderaxespad=0)
 coverage=fig.add_axes([.17,.12,.29,.21]);fig.text(.035,.43,">120s coverage (n=8)",color=PLUM,fontsize=9.2,fontweight="bold")
 cov=[100*look[m]["evidence_hit_rate"] for m in ("M2-causal","M3-Focus")];coverage.barh([1,0],cov,height=.5,color=[SLATE,TEAL]);coverage.set_yticks([1,0],["M2-causal","M3-Focus"]);coverage.set_xlim(0,112);coverage.set_xticks([0,50,100],["0%","50%","100%"]);coverage.spines[["top","right","left"]].set_visible(False);coverage.tick_params(axis="both",length=0,labelsize=7.8)
 for yy,v in zip([1,0],cov):coverage.text(v+1.5,yy,f"{v:.1f}%",va="center",fontsize=8,color=TEAL)
 names=("4B","8B","30B-A3B","Gemma-3-12B");cnt=np.array([100*qtype[n]["Counting"]["accuracy"] for n in names]);oth=np.array([100*qtype[n]["Non-Counting"]["accuracy"] for n in names]);gap=oth-cnt;xx=np.arange(4);w=.33
 counting=fig.add_axes([.62,.54,.34,.27]);fig.text(.54,.94,"Counting vs. other questions",color=PLUM,fontsize=9.5,fontweight="bold");fig.text(.54,.85,f"100% evidence; counting gap: {gap.min():.1f}-{gap.max():.1f} pts",color=SLATE,fontsize=7.2)
 counting.bar(xx-w/2-.02,cnt,w,color=BRICK,label="Counting (n=15)");counting.bar(xx+w/2+.02,oth,w,color=TEAL,label="Non-counting (n=135)");counting.set_xticks(xx,["4B","8B","30B-A3B","Gemma"]);counting.set_ylim(0,80);counting.set_yticks([0,25,50,75],["0","25","50","75%"]);counting.grid(axis="y",color=GRID,linewidth=.6);counting.spines[["top","right","left"]].set_visible(False);counting.tick_params(axis="both",length=0,labelsize=7.5)
 counting.legend(frameon=False,fontsize=6.6,ncols=2,loc="upper center",bbox_to_anchor=(.5,1.16),handlelength=.9,columnspacing=.5,borderaxespad=0)
 for x0,v1,v2 in zip(xx,cnt,oth):counting.text(x0-w/2-.02,v1+1.4,f"{v1:.1f}",ha="center",va="bottom",fontsize=6.5,color=BRICK);counting.text(x0+w/2+.02,v2+1.4,f"{v2:.1f}",ha="center",va="bottom",fontsize=6.5,color=TEAL)
 scaling=fig.add_axes([.62,.12,.34,.21]);score=[float(prior["accuracy_pct"]),float(event["accuracy_pct"])];fig.text(.54,.43,f"Jake-500 DeepSeek-V3.2: +{score[1]-score[0]:.1f} pts",color=PLUM,fontsize=9,fontweight="bold")
 scaling.barh([1,0],score,color=[SLATE,TEAL],height=.56);scaling.set_yticks([1,0],["No evidence","Captions"]);scaling.set_xlim(0,68);scaling.set_xticks([0,25,50],["0%","25%","50%"]);scaling.spines[["top","right","left"]].set_visible(False);scaling.tick_params(axis="both",length=0,labelsize=7.8)
 for yy,v in zip([1,0],score):scaling.text(v+1,yy,f"{v:.1f}%",va="center",fontsize=8,color=TEAL)
 fig.savefig(FIG/"poster_diagnostics.pdf",pad_inches=.015);plt.close(fig)

if __name__=="__main__":main()

