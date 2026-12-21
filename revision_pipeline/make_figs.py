"""Figures from out/results.json and out/lime.json -> out/*.png"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("out/results.json"))["WDBC"]; L=json.load(open("out/lime.json"))
y=np.array(R["y"]); plt.rcParams.update({"font.size":14})
# reliability diagram (10-fold out-of-fold probabilities, 8 equal-width bins)
fig,ax=plt.subplots(figsize=(7,6)); ax.plot([0,1],[0,1],"k--",lw=1,label="Perfect calibration")
for n,c in [("AdaBoost","#c0392b"),("Logistic Regression","#2e6da4"),("SVC","#27ae60"),("Random Forest","#8e6bb0")]:
    p=np.array(R["oof"][n]); b=np.minimum((p*8).astype(int),7); xs,ys=[],[]
    for k in range(8):
        m=b==k
        if m.sum()>=3: xs.append(p[m].mean()); ys.append(y[m].mean())
    ax.plot(xs,ys,"o-",color=c,label=f"{n} (Brier {R['cv'][n]['brier']:.3f})",lw=2)
ax.set_xlabel("Mean predicted probability of malignancy"); ax.set_ylabel("Observed fraction malignant"); ax.legend(fontsize=11,loc="upper left"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("out/reliability.png",dpi=300); plt.close()
# global LIME importance (training rows, 80/20 split) + fold selection frequency
t=L["top10_adaboost"][::-1]; f=L["selection_frequency"]
fig,ax=plt.subplots(figsize=(9,6)); ax.barh([a for a,_ in t],[b for _,b in t],color="#2e6da4")
for i,(a,b) in enumerate(t): ax.text(b+.001,i,f"selected in {f[a]}/10 folds",va="center",fontsize=11)
ax.set_xlabel("Mean |LIME weight| over 50 training rows (AdaBoost)"); ax.set_xlim(0,.075); plt.tight_layout(); plt.savefig("out/lime_global.png",dpi=300); plt.close()
# confusion matrix of AdaBoost on the 114 hold-out samples (Figure 2)
h=R["holdout"]["AdaBoost"]; cm=np.array([[h["tn"],h["fp"]],[h["fn"],h["tp"]]])
fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(cm,cmap="Blues",vmin=0)
ax.set_xticks([0,1],["Benign","Malignant"]); ax.set_yticks([0,1],["Benign","Malignant"],rotation=90,va="center")
ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title("Confusion matrix - AdaBoost classifier")
for i in range(2):
    for j in range(2): ax.text(j,i,int(cm[i,j]),ha="center",va="center",fontsize=22,color="white" if cm[i,j]>cm.max()/2 else "black")
fig.colorbar(im,ax=ax); plt.tight_layout(); plt.savefig("out/confusion_matrix_adaboost.png",dpi=300); plt.close()
