import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
INK="#1B2A3A"; RED="#C8442B"; TEAL="#1F6FB2"; GREY="#8A94A0"; AMB="#D9952B"; CARD="#FFFFFF"
FS=18
plt.rcParams.update({"font.family":"Liberation Sans","font.size":FS,"axes.edgecolor":INK,"axes.labelcolor":INK,"text.color":INK,
 "xtick.color":INK,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":1.3,
 "xtick.major.width":1.3,"ytick.major.width":1.3,"xtick.major.size":6,"ytick.major.size":6,
 "figure.facecolor":CARD,"axes.facecolor":CARD,"savefig.facecolor":CARD})
W=9.95
def save(f,n): f.savefig(n,dpi=220); plt.close(f)

# A: shapes, two models
x=np.arange(4); xl=["0.1%","1%","5%","10%"]
Q25={"Scale every weight by one factor":(TEAL,"-","o",[(-0.0001,-0.0002,0.0),(0.0008,-0.0005,0.0020),(0.0447,0.0383,0.0517),(0.2127,0.1985,0.2268)]),
   "Subtract a constant":(INK,"-","s",[(-0.0002,-0.0005,0.0001),(0.0042,0.0014,0.0068),(0.1634,0.1495,0.1772),(1.3812,1.2913,1.4777)]),
   "Cap the largest weights":(RED,"-","D",[(3.8255,3.7385,3.9135),(5.2026,4.8725,5.5366),(5.7221,5.4968,5.9669),(6.9301,6.7181,7.16)]),
   "Cap, top 0.01% spared":(AMB,"--","D",[(0.0259,0.0202,0.0319),(0.2138,0.1954,0.2340),(1.3432,1.2625,1.4204),(4.1959,4.0418,4.3454)])}
Q3={"Subtract a constant":[0.0002,0.014,0.189,0.735],"Cap the largest weights":[0.194,1.670,4.873,8.387],"Cap, top 0.01% spared":[0.012,0.115,0.605,1.474]}
f,axs=plt.subplots(1,2,figsize=(W,5.6),sharey=True)
for k,(c,ls,m,v) in Q25.items():
    y=np.array([a for a,_,_ in v]); lo=np.array([b for _,b,_ in v]); hi=np.array([c_ for _,_,c_ in v])
    axs[0].errorbar(x,y,yerr=[y-lo,hi-y],color=c,ls=ls,marker=m,ms=9,lw=3,capsize=5,capthick=2,label=k)
    if k in Q3: axs[1].plot(x,Q3[k],color=c,ls=ls,marker=m,ms=9,lw=3)
for ax,t in zip(axs,["Qwen2.5-0.5B","Qwen3-1.7B"]):
    ax.set_yscale("symlog",linthresh=0.01,linscale=0.6); ax.set_ylim(-0.004,14)
    ax.set_yticks([0,0.01,0.1,1,10]); ax.set_yticklabels(["0","0.01","0.1","1","10"]); ax.minorticks_off()
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_xlim(-0.3,3.3); ax.set_title(t,fontsize=FS,fontweight="bold")
axs[0].set_ylabel("Loss increase (log scale)"); f.supxlabel("Share of each matrix's norm removed",fontsize=FS,y=0.2)
f.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=16,loc="lower center",ncol=2,handlelength=2,columnspacing=1.5,bbox_to_anchor=(0.5,0.0))
f.tight_layout(rect=(0,0.2,1,1)); save(f,"a_shapes.png")

# B: training after shrink, dot plot
C=[("No shrink",GREY,[2.6435,2.6611,2.6560]),("Higher learning rate only",GREY,[2.6533,2.6716,2.6636]),
   ("Scale by 0.9",TEAL,[2.6508,2.6746,2.6640]),("Scale by 0.8",TEAL,[2.6848,2.7152,2.6985]),
   ("Subtract, norm x0.9",INK,[2.7074,2.7286,2.7233]),("Subtract, norm x0.8",INK,[2.9284,2.9512,3.0321]),
   ("Cap largest 0.1%",RED,[2.6985,2.7177,2.7149]),("Cap 0.1%, top spared",AMB,[2.6458,2.6622,2.6551])]
f,ax=plt.subplots(figsize=(W,4.15))
for i,(n,c,v) in enumerate(C):
    yy=len(C)-1-i; ax.plot(v,[yy]*3,"o",color=c,ms=11,alpha=0.85); ax.plot([np.mean(v)]*2,[yy-0.28,yy+0.28],color=c,lw=3)
    ax.text(max(v)+0.012,yy,f"{np.mean(v):.3f}",va="center",fontsize=16,color=c,fontweight="bold")
ax.axvline(np.mean(C[0][2]),color=GREY,ls=":",lw=2,zorder=0)
ax.set_yticks(range(len(C))); ax.set_yticklabels([c[0] for c in C][::-1]); ax.tick_params(axis="y",length=0)
ax.set_xlim(2.62,3.1); ax.set_xlabel("Wikipedia loss after 300 training steps (lower is better)")
f.tight_layout(); save(f,"b_train.png")

# C: Q/K controls
G=[("Qwen2.5\nfunction-preserving\nrescale",[-0.0003,0.0002],GREY),("Qwen3\nshrink x0.8\n(normalized Q, K)",[0.0003,-0.0002],GREY),
   ("Qwen2.5\nshrink x0.8\nall weights trained",[0.0166,0.0182],RED),("Qwen2.5\nshrink x0.8\nonly Q, K trained",[0.0490,0.0494],RED)]
f,ax=plt.subplots(figsize=(W,4.2))
for i,(n,v,c) in enumerate(G):
    ax.bar(i,np.mean(v),0.6,color=c); ax.plot([i-0.12,i+0.12],v,"o",color=INK,ms=8)
    ax.text(i,max(max(v),0)+0.003,(f"{np.mean(v):+.3f}" if abs(np.mean(v))>0.001 else "0.000"),ha="center",fontsize=17,fontweight="bold")
ax.axhline(0,color=INK,lw=1.3); ax.set_xticks(range(4)); ax.set_xticklabels([g[0] for g in G],fontsize=15); ax.tick_params(axis="x",length=0)
ax.set_ylim(-0.006,0.062); ax.set_ylabel("End loss minus its\nlearning-rate control")
f.tight_layout(); save(f,"c_qk.png")

# D: two weights
f,ax=plt.subplots(figsize=(W,4.3))
lab=["Layer-2 weight\nzeroed","Layer-3 weight\nzeroed","Sum of the\ntwo costs","Both\nzeroed"]
v=[1.4875,0.0873,1.5748,6.9184]; ci=[(1.3864,1.6061),(0.0790,0.0965),None,(6.7458,7.0887)]; cols=[GREY,GREY,"none",RED]
for i,(a,c) in enumerate(zip(v,cols)):
    ax.bar(i,a,0.62,color=c,edgecolor=(INK if c=="none" else c),lw=2,ls=("--" if c=="none" else "-"))
    if ci[i]: ax.errorbar(i,a,yerr=[[a-ci[i][0]],[ci[i][1]-a]],color=INK,capsize=7,lw=2,capthick=2)
    ax.text(i,(ci[i][1] if ci[i] else a)+0.15,f"+{a:.2f}",ha="center",va="bottom",fontsize=21,fontweight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylim(0,8.3); ax.set_yticks([0,2,4,6,8])
ax.set_ylabel("Loss increase, no training"); ax.tick_params(axis="x",length=0)
f.tight_layout(); save(f,"d_two.png")

# E: channel
f,ax=plt.subplots(figsize=(W,4.5))
lab=["Nothing\nzeroed","Layer-2 weight\nzeroed","Layer-3 weight\nzeroed","Both\nzeroed"]
l2=[777,27,777,27]; l3=[888,810,350,159]; loss=[2.95,4.43,3.03,9.86]
for i in range(4):
    ax.bar(i,l2[i],0.62,color=INK,label="Layer 2 writes" if i==0 else None)
    ax.bar(i,l3[i],0.62,bottom=l2[i],color=TEAL,label="Layer 3 writes" if i==0 else None)
    ax.text(i,l2[i]/2,str(l2[i]),ha="center",va="center",color="white",fontsize=18,fontweight="bold") if l2[i]>100 else None
    ax.text(i,l2[i]+l3[i]/2,str(l3[i]),ha="center",va="center",color="white",fontsize=18,fontweight="bold")
    ax.text(i,l2[i]+l3[i]+45,f"loss {loss[i]:.2f}",ha="center",va="bottom",fontsize=18,color=(RED if i==3 else INK),fontweight=("bold" if i==3 else "normal"))
ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylim(0,2200); ax.set_yticks([0,500,1000,1500,2000])
ax.set_ylabel("Written into channel 62\n(first token)"); ax.tick_params(axis="x",length=0)
ax.legend(frameon=False,fontsize=16,loc="upper right",borderaxespad=0.0)
f.tight_layout(); save(f,"e_channel.png")

# F: healing slopes
runs=[("Nothing zeroed",GREY),("Layer-2 weight zeroed",INK),("Both zeroed",RED)]
wiki=[(2.9457,2.6535),(4.4332,2.6721),(9.8640,2.6939)]; code=[(0.9500,1.0077),(1.7961,1.1959),(10.0237,3.0605)]; sig=[(1650,1650),(850,950),(200,50)]
f,axs=plt.subplots(1,2,figsize=(W,5.2))
def slope(ax,data,title,fmt,log,dy=None):
    for j,((a,b),(n,c)) in enumerate(zip(data,runs)):
        ax.plot([0,1],[a,b],color=c,marker="o",ms=10,lw=3.5,label=n); o=(dy or {}).get(j,(0,0))
        ax.annotate(fmt.format(a),(0,a),xytext=(-10,o[0]),textcoords="offset points",ha="right",va="center",color=c,fontsize=16,fontweight="bold")
        ax.annotate(fmt.format(b),(1,b),xytext=(10,o[1]),textcoords="offset points",ha="left",va="center",color=c,fontsize=16,fontweight="bold")
    if log: ax.set_yscale("log")
    ax.minorticks_off(); ax.set_xticks([0,1]); ax.set_xticklabels(["Step 0","Step 300"],fontsize=16); ax.set_xlim(-0.7,1.7)
    ax.set_title(title,fontsize=18,fontweight="bold",pad=12)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y",length=0,labelleft=False); ax.tick_params(axis="x",length=0)
slope(axs[0],wiki,"Wikipedia loss\n(trained on)","{:.2f}",True,{0:(0,-17),1:(0,0),2:(0,17)}); axs[0].set_ylim(0.8,13)
slope(axs[1],code,"Python code loss\n(never trained on)","{:.2f}",True,{0:(-3,-11),1:(3,11)}); axs[1].set_ylim(0.8,13)
h,l=axs[0].get_legend_handles_labels()
f.legend(h,l,frameon=False,ncol=3,loc="lower center",fontsize=16,handlelength=1.4,columnspacing=1.2,bbox_to_anchor=(0.5,0.0))
f.tight_layout(rect=(0,0.08,1,1),w_pad=0.3); save(f,"f_heal.png")

# G: gap by domain after training
dom=["Wikipedia\n(trained on)","General\nweb text","Biomedical","Python\ncode"]
g1=[0.019,0.095,0.075,0.189]; g2=[0.041,0.406,0.292,2.053]
f,ax=plt.subplots(figsize=(W,4.2)); xx=np.arange(4); w=0.36
ax.bar(xx-w/2,g1,w,color=INK,label="Layer-2 weight zeroed"); ax.bar(xx+w/2,g2,w,color=RED,label="Both zeroed")
for i in range(4):
    ax.text(xx[i]-w/2,g1[i]+0.03,f"{g1[i]:.2f}",ha="center",fontsize=16,color=INK,fontweight="bold")
    ax.text(xx[i]+w/2,g2[i]+0.03,f"{g2[i]:.2f}",ha="center",fontsize=16,color=RED,fontweight="bold")
ax.set_xticks(xx); ax.set_xticklabels(dom); ax.tick_params(axis="x",length=0); ax.set_ylim(0,2.4)
ax.set_ylabel("Loss above the undamaged\nmodel after training"); ax.legend(frameon=False,fontsize=16,loc="upper left")
f.tight_layout(); save(f,"g_domains.png")

# H: schematic
f,ax=plt.subplots(figsize=(W,4.0)); ax.set_xlim(0.3,10); ax.set_ylim(0,9.7); f.subplots_adjust(0,0,1,1); ax.axis("off")
ax.add_patch(Rectangle((1.2,0.7),1.5,8.3,color="#D9DDE3")); ax.add_patch(Rectangle((1.75,0.7),0.4,8.3,color=TEAL))
ax.text(1.95,9.25,"channel 62",ha="center",fontsize=16,color=TEAL,fontweight="bold")
ax.text(0.95,4.85,"residual stream (896 channels)",rotation=90,ha="center",va="center",fontsize=16,color="#5B6673")
def mlp(y,name,wt,wr):
    ax.add_patch(FancyBboxPatch((4.6,y),4.9,1.9,boxstyle="round,pad=0.02,rounding_size=0.15",fc="white",ec=INK,lw=2))
    ax.text(7.05,y+1.3,name,ha="center",va="center",fontsize=18,fontweight="bold")
    ax.text(7.05,y+0.55,f"one weight = {wt}",ha="center",va="center",fontsize=17,color=RED,fontweight="bold")
    ax.add_patch(FancyArrowPatch((2.75,y+0.35),(4.55,y+0.35),arrowstyle="-|>",mutation_scale=20,lw=2,color=GREY))
    ax.add_patch(FancyArrowPatch((4.55,y+1.5),(2.2,y+1.5),arrowstyle="-|>",mutation_scale=24,lw=3.5,color=TEAL))
    ax.text(3.45,y+1.72,f"writes {wr}",ha="center",va="bottom",fontsize=16,color=TEAL,fontweight="bold")
    ax.text(3.6,y+0.08,"reads",ha="center",va="top",fontsize=14,color="#5B6673")
mlp(1.6,"Layer 2 MLP","−0.449","777"); mlp(5.3,"Layer 3 MLP","−0.520","888")
ax.add_patch(FancyArrowPatch((1.95,8.3),(1.95,9.05),arrowstyle="-|>",mutation_scale=22,lw=3,color=TEAL))
ax.text(3.0,8.45,"1667 after layer 3, then 20 more layers",ha="left",va="center",fontsize=16,color=INK)
ax.text(1.95,0.35,"layers 0 and 1",ha="center",va="center",fontsize=14,color="#5B6673")
save(f,"h_diagram.png")

# J: pair controls
f,ax=plt.subplots(figsize=(W,3.3))
labs=["The two critical weights","2nd-largest weight of each matrix","3rd to 11th largest (worst of 9 pairs)","Random large weights (worst of 10 pairs)","Random weights, same row (worst of 10)"]
vals=[6.9184,0.0538,0.0002,0.0001,0.00005]; txt=["+6.92","+0.05","+0.0002","+0.0001","0.0000"]
cols=[RED,GREY,GREY,GREY,GREY]
for i,(v,c,t) in enumerate(zip(vals,cols,txt)):
    yy=len(vals)-1-i; ax.barh(yy,v,0.62,left=3e-5,color=c); ax.text(max(v,3e-5)*1.35,yy,t,va="center",fontsize=17,fontweight="bold",color=(RED if i==0 else INK))
ax.set_xscale("log"); ax.set_xlim(3e-5,150); ax.set_xticks([1e-4,1e-2,1]); ax.set_xticklabels(["0.0001","0.01","1"]); ax.minorticks_off()
ax.set_yticks(range(len(vals))); ax.set_yticklabels(labs[::-1],fontsize=16); ax.tick_params(axis="y",length=0)
ax.set_xlabel("Loss increase when the pair is zeroed (log scale)",fontsize=16)
f.tight_layout(); save(f,"j_controls.png")

# K: the four shrink shapes as functions
f,axs=plt.subplots(1,4,figsize=(W,3.0),sharey=True)
x=np.linspace(-1,1,401)
fs=[("Scale",0.7*x,TEAL),("Subtract",np.sign(x)*np.clip(np.abs(x)-0.3,0,None),INK),("Cap",np.clip(x,-0.6,0.6),RED),("Cap, top spared",np.where(np.abs(x)>0.85,x,np.clip(x,-0.5,0.5)),AMB)]
for ax,(t,y,c) in zip(axs,fs):
    ax.plot(x,x,ls="--",color=GREY,lw=1.5)
    if t=="Cap, top spared":
        for m in (x<-0.85,(x>=-0.85)&(x<=0.85),x>0.85): ax.plot(x[m],y[m],color=c,lw=3.5)
    else: ax.plot(x,y,color=c,lw=3.5)
    ax.set_title(t,fontsize=16,fontweight="bold",color=c); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    ax.axhline(0,color=INK,lw=0.8); ax.axvline(0,color=INK,lw=0.8)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_xlabel("weight before",fontsize=14)
axs[0].set_ylabel("weight after",fontsize=14)
f.tight_layout(w_pad=0.5); save(f,"k_shapes_def.png")

# P: patching
f,ax=plt.subplots(figsize=(9.95,3.6))
labs=["Both weights zeroed","... and healthy channel 62 put back","... and healthy channel 490 put back (control)","Healthy model given the damaged channel 62"]
vals=[6.9184,0.6175,6.4241,5.8785]; ci=[(6.7458,7.0887),(0.5763,0.6578),(6.2512,6.5976),(5.7151,6.0366)]
cols=[RED,TEAL,GREY,INK]
for i,(v,c) in enumerate(zip(vals,cols)):
    yy=len(vals)-1-i; ax.barh(yy,v,0.62,color=c); ax.errorbar(v,yy,xerr=[[v-ci[i][0]],[ci[i][1]-v]],color="#000000",capsize=5,lw=1.8)
    ax.text(ci[i][1]+0.12,yy,f"+{v:.2f}",va="center",fontsize=17,fontweight="bold",color=c)
ax.set_yticks(range(len(vals))); ax.set_yticklabels(labs[::-1],fontsize=16); ax.tick_params(axis="y",length=0)
ax.set_xlim(0,8.2); ax.set_xlabel("Loss increase on Wikipedia text, no training",fontsize=16)
f.tight_layout(); save(f,"p_patch.png")
