"""Figures for the QCA manuscript. Run after generating the six CSV files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from simulation_qq import OUT
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.labelsize":9,
                     "legend.fontsize":8,"pdf.fonttype":42,"ps.fonttype":42,
                     "axes.spines.right":False,"axes.spines.top":False,
                     "mathtext.fontset":"stix","axes.titleweight":"bold"})
N="#142E47"
B="#185F91"
G="#007567"
O="#A64118"
M="#536578"
bg="#EDF3F7"
W=5.9
def finish(f,i):
    for ext in ("pdf","eps","png"):
        f.savefig(OUT/f"figure{i}.{ext}",dpi=400,facecolor="white",metadata={"Creator":"M. Sait Dündar"})
    plt.close(f)
def page(h):
    f=plt.figure(figsize=(W,h))
    ax=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,h))
    ax.axis("off")
    return f,ax
def arrow(ax,x,y,u,v,col=M):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=10,color=col,lw=1.1))
def box(ax,x,y,w,h,t,s,colour=bg,ink=N):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.005,rounding_size=0.06",
                                linewidth=.6,edgecolor=ink,facecolor=colour))
    ax.text(x+w/2,y+h*.68,t,color=ink,ha="center",va="center",fontsize=9.4,weight="bold")
    ax.text(x+w/2,y+h*.3,s,color=ink,ha="center",va="center",fontsize=8.5)
def data(name):
    return np.loadtxt(OUT/(name+".csv"),delimiter=",",skiprows=1)

def diagrams():
    f,a=page(3.35)
    cells=[("L0   Encoding","Prepare a probe"),("L1   Working state","Evolve the state"),
           ("L2   Memory","Store order and result"),("L3   Association","Combine cues"),
           ("L4   Decision","Read both outcomes"),("L5   Policy","Propose an action"),
           ("L6   Consolidation","Replay or dephase"),("L7   Monitoring","Estimate uncertainty"),
           ("L8   Verification","Check before acting")]
    for j,(t,s) in enumerate(cells):
        x=.07+(j%3)*1.96
        y=2.27-(j//3)*.84
        box(a,x,y,1.81,.69,t,s,["#EAF3F8","#E3F3EF","#FCF1E8"][j//3],[N,G,O][j//3])
    a.text(.07,3.14,"Functional layers",fontsize=10,color=N,weight="bold",va="center")
    a.text(.07,.34,"Implementation choices",color=M,fontsize=8.8,weight="bold")
    a.text(.07,.10,"Quantum-like model    /    Hybrid device module    /    Quantum-native memory",fontsize=8.65,color=N)
    finish(f,1)
    f,a=page(2.07)
    for k,(tit,s1,s2) in enumerate([("Prepare","First outcome","sets the state"),("Transform","Rotate and","attenuate"),("Read","Measure along","the second axis")]):
        x=.03+k*2
        box(a,x,1.05,1.78,.93,tit,s1+"\n"+s2)
        if k<2:arrow(a,x+1.79,1.5,x+1.99,1.5)
    a.text(.07,.72,r"$A\to B$",fontsize=11,color=G,weight="bold")
    a.text(.07,.28,r"$B\to A$",fontsize=11,color=O,weight="bold")
    for j,col in enumerate((G,O)):
        length=[.75,.25][j]
        y=.77-.44*j
        a.barh([y],[3.3],height=.21,left=.84,color=bg)
        a.barh([y],[3.3*length],height=.21,left=.84,color=col,hatch=['','//'][j],edgecolor="white",lw=.4)
        a.text(4.29,y,f"P(agree) = {length:.2f}",fontsize=9,color=col,va="center")
    finish(f,2)
    f,a=page(2.62)
    for j,(title,sub) in enumerate([("Probe pair","Order + two bits"),("Features","Order + parity"),("Policy","Propose a sign"),("Memory","Log both actions"),("Feedback","Score execution"),("Gate","Accept or defer")]):
        x=.06+(j%3)*2
        y=(1.61 if j<3 else .57)
        box(a,x,y,1.75,.72,title,sub,["#EAF3F8","#E3F3EF","#FCF1E8"][j%3],[N,G,O][j%3])
    for i in [1.82,3.82]:
        arrow(a,i,1.97,i+.24,1.97)
        arrow(a,i+.24,.93,i,.93)
    arrow(a,4.93,1.61,4.93,1.29)
    arrow(a,.93,1.29,.93,1.61)
    a.text(2.95,.23,"The benchmark uses a pass-through gate and one rewarded trial per episode.",ha="center",color=N,fontsize=8.2)
    finish(f,3)

def charts():
    c=data("controls")
    grid=data("grid")
    f,ax=plt.subplots(1,2,figsize=(W,2.52))
    f.subplots_adjust(left=.115,right=.965,wspace=.47,top=.81,bottom=.22)
    a=ax[0]
    a.hist(c[:,6],bins=np.linspace(-1,1,41),color=B,edgecolor="white",lw=.4)
    a.axvline(0,color=O,lw=1.5,ls="--")
    a.set(xlabel="Agreement difference q",ylabel="Number of draws",xlim=(-1,1))
    a.set_title("(a) Independent copying",loc="left",fontsize=9.4)
    a=ax[1]
    for lam,ls,col in [(0,"-",N),(.5,"--",G),(1,":",O)]:
        sel=grid[(grid[:,2]==lam)&(grid[:,1]==30)&(grid[:,3]==0)]
        a.plot(sel[:,0],sel[:,5],ls=ls,marker="o",ms=3.5,c=col,label=r"$\lambda$ = "+str(lam))
    a.set(xlabel="Axis angle (degrees)",ylabel="Agreement difference q",xticks=[30,60,90,120,150],ylim=(-.04,.59))
    a.set_title("(b) Rotation by 30°",loc="left",fontsize=9.4)
    a.legend(loc="lower center",ncol=3,fontsize=8.0,frameon=False,bbox_to_anchor=(.5,.113),columnspacing=.7,handlelength=1.1)
    finish(f,4)
    x=data("xor").reshape(100,141,5)
    y=data("policy").reshape(100,141,3)
    f,ax=plt.subplots(1,2,figsize=(W,2.7))
    f.subplots_adjust(left=.10,right=.965,wspace=.28,top=.82,bottom=.21)
    for j,(a,arr,ss) in enumerate([(ax[0],x,[("CX",B,"-"),("CZ",O,"--"),("Local",M,":")]),(ax[1],y,[("CZ",G,"-")])]):
        for i,(tag,col,ls) in enumerate(ss):
            l,mid,h=np.quantile(arr[:,:,i+2],[.1,.5,.9],axis=0)
            a.plot(mid,color=col,label=tag,ls=ls,lw=1.55)
            if tag=="CZ":
                a.plot(l,color=col,lw=.7,ls=":")
                a.plot(h,color=col,lw=.7,ls=":")
        a.set(xlabel="Gradient steps",xlim=(0,140),xticks=[0,35,70,105,140])
        if j==0:
            a.set(ylabel="Expected reward",ylim=(.25,1.05))
            a.legend(loc="center right",ncol=1,frameon=False,bbox_to_anchor=(.99,.64))
        else:
            a.set(ylim=(.33,.81))
            a.axhline(.75,color=N,ls="--",lw=1,label="Bayes")
            a.axhline(.50,color=M,ls="-.",lw=1.2,label="One bit")
            a.legend(frameon=False,loc="lower center",ncol=3,fontsize=8.5,
                     columnspacing=.7,handlelength=1.25,handletextpad=.45)
        a.set_title(["(a) Deterministic XOR","(b) Hidden rotation"][j],loc="left",fontsize=9.5)
    finish(f,5)
    y=data("transfer")
    f,ax=plt.subplots(1,2,figsize=(W,2.65))
    f.subplots_adjust(left=.12,right=.96,wspace=.2,top=.79,bottom=.26)
    for cond,a in enumerate(ax):
        a.axhline(0,lw=1,color=M)
        for j,(n,m) in enumerate([(12,16),(12,128),(64,16),(64,128)]):
            r=y[(y[:,1]==n)&(y[:,2]==m)&(y[:,3]==cond)]
            z=(r[:,5]-r[:,8])*100
            a.errorbar(j,z.mean(),yerr=2*z.std(ddof=1)/np.sqrt(len(z)),fmt="os"[cond],ms=5,c=[B,O][cond],capsize=3)
        a.set(xlim=(-.48,3.48),ylim=(-3.8,2.6),xticks=np.arange(4),xticklabels=["12\n16","12\n128","64\n16","64\n128"],yticks=[-3,-2,-1,0,1,2])
        if cond:a.set(yticklabels=[])
        else:a.set(ylabel="Accuracy difference (pp)")
        a.set_title(["(a) Matched attenuation","(b) Unequal attenuation"][cond],loc="left",fontsize=9.6)
    f.text(.54,.022,"Calibration pairs (top) and shots per sign (bottom)",ha="center",fontsize=8.5)
    finish(f,6)
    f,a=page(2.07)
    for i,(label,topic,task) in enumerate([("Now","Classical replay","Replicate channel tests"),("Next","Device comparison","Match shots and costs"),("Open question","Persistent memory","Test coherent storage")]):
        y=1.52-.65*i
        a.text(.04,y+.17,label,va="center",fontsize=9.1,color=[B,G,O][i],weight="bold")
        a.text(1.6,y+.17,topic,va="center",fontsize=9,color=N)
        a.text(3.55,y+.17,task,va="center",fontsize=8.9,color=N)
        a.plot([.04,5.84],[y-.12]*2,color="#B3C4D0",lw=.65)
    finish(f,7)

if __name__=="__main__":
    diagrams()
    charts()
