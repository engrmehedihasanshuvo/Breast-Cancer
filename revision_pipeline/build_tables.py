"""LaTeX table bodies generated from out/*.json -> out/tables.json (no hand-typed numbers)."""
import json
R=json.load(open("out/results.json")); L=json.load(open("out/lime.json")); W=R["WDBC"]
f=lambda x,d=4: f"{x:.{d}f}"
order_h=sorted(W["holdout"],key=lambda n:-W["holdout"][n]["acc"]); order_c=sorted(W["cv"],key=lambda n:-W["cv"][n]["acc"][0])
T={}
# holdout
r=["Model & Accuracy (95\\% CI) & F1 & Precision & Sensitivity & Specificity & ROC-AUC \\\\ \\hline"]
for n in order_h:
    h=W["holdout"][n]; r.append(f"{n} & {f(h['acc'])} ({f(h['acc_ci'][0],3)}--{f(h['acc_ci'][1],3)}) & {f(h['f1'])} & {f(h['prec'])} & {f(h['sens'])} & {f(h['spec'])} & {f(h['auc'])} \\\\")
T["holdout"]="\n".join(r)
# cv
r=["Model & Accuracy mean $\\pm$ SD & 95\\% CI & F1 & Precision & Sensitivity & Specificity & ROC-AUC \\\\ \\hline"]
for n in order_c:
    c=W["cv"][n]; r.append(f"{n} & {f(c['acc'][0])} $\\pm$ {f(c['acc'][1])} & {f(c['acc_ci'][0],3)}--{f(c['acc_ci'][1],3)} & {f(c['f1'][0])} & {f(c['prec'][0])} & {f(c['sens'][0])} & {f(c['spec'][0])} & {f(c['auc'][0])} \\\\")
T["cv"]="\n".join(r)
# confusion counts
r=["Model & TN & FP & FN & TP \\\\ \\hline"]
for n in order_h:
    h=W["holdout"][n]; r.append(f"{n} & {h['tn']} & {h['fp']} & {h['fn']} & {h['tp']} \\\\")
T["conf"]="\n".join(r)
# tuned
r=["Model & Default: holdout acc. & Tuned: holdout acc. & Tuned: nested 10-fold CV acc. \\\\ \\hline"]
for n in order_c:
    t=W["tuned_holdout"][n]; r.append(f"{n} & {f(W['holdout'][n]['acc'])} & {f(t['acc'])} & {f(W['tuned_nested_cv'][n][0])} $\\pm$ {f(W['tuned_nested_cv'][n][1])} \\\\")
T["tuned"]="\n".join(r)
# hyper grid
G={"AdaBoost":"n\\_estimators $\\in$ \\{50,100,200\\}; learning\\_rate $\\in$ \\{0.1,0.5,1.0\\}",
"Logistic Regression":"C $\\in$ \\{0.01,0.1,1,10,100\\}",
"SVC":"C $\\in$ \\{0.1,1,10,100\\}; gamma $\\in$ \\{scale,0.01,0.001\\}",
"Random Forest":"n\\_estimators $\\in$ \\{100,300\\}; max\\_depth $\\in$ \\{None,5,10\\}; min\\_samples\\_split $\\in$ \\{2,5\\}",
"Gradient Boosting":"n\\_estimators $\\in$ \\{100,200\\}; learning\\_rate $\\in$ \\{0.05,0.1\\}; max\\_depth $\\in$ \\{2,3\\}",
"Extra Trees":"n\\_estimators $\\in$ \\{100,300\\}; max\\_depth $\\in$ \\{None,5,10\\}; min\\_samples\\_split $\\in$ \\{2,5\\}",
"Decision Tree":"criterion $\\in$ \\{gini,entropy\\}; max\\_depth $\\in$ \\{None,3,5,7\\}; min\\_samples\\_split $\\in$ \\{2,5,10\\}",
"Gaussian NB":"var\\_smoothing $\\in$ \\{1e-9,1e-8,1e-7,1e-6\\}"}
r=["Classifier & Search grid & Selected on the training split \\\\ \\hline"]
for n in G:
    us="\\_"; b=", ".join(k.replace("_",us)+"="+str(v) for k,v in W["tuned_holdout"][n]["best"].items()); r.append(f"{n} & {G[n]} & {b} \\\\")
T["hyper"]="\n".join(r)
# stats
S=W["stats"]; r=["Model & Wilcoxon vs. "+S["best_cv"]+" (raw $p$) & Holm-adjusted $p$ & McNemar vs. AdaBoost (hold-out, $p$) \\\\ \\hline"]
for n in order_c:
    if n==S["best_cv"]: w=("--","--")
    else: w=(f(S["wilcoxon_vs_best"][n][0],3),f(S["wilcoxon_vs_best"][n][1],3))
    m="--" if n=="AdaBoost" else f(S["mcnemar_holdout_vs_adaboost"][n],3)
    r.append(f"{n} & {w[0]} & {w[1]} & {m} \\\\")
T["stats"]="\n".join(r)
# calibration
r=["Model & Brier score & ECE (10 bins) \\\\ \\hline"]
for n in order_c: r.append(f"{n} & {f(W['cv'][n]['brier'])} & {f(W['cv'][n]['ece'])} \\\\")
c=W["calibration_adaboost_sigmoid"]; r.append(f"AdaBoost + sigmoid (Platt) calibration & {f(c['brier'])} & {f(c['ece'])} \\\\")
T["cal"]="\n".join(r)
# ablation
A=L["ablation_adaboost"]; names={"all30":"All features (30)","lime10":"LIME top-10, chosen inside each fold (10)","random10":"Random 10 features, 10 draws per fold (10)","worst10":"``Worst'' group only (10)","mean10":"``Mean'' group only (10)","error10":"``Error'' group only (10)"}
r=["Feature subset & CV accuracy mean $\\pm$ SD & CV F1 mean $\\pm$ SD \\\\ \\hline"]
for k,n in names.items(): r.append(f"{n} & {f(A[k]['acc'][0])} $\\pm$ {f(A[k]['acc'][1])} & {f(A[k]['f1'][0])} $\\pm$ {f(A[k]['f1'][1])} \\\\")
T["ablation"]="\n".join(r)
# external datasets
r=["Model & WBCO: CV acc. & WBCO: ROC-AUC & BCC: CV acc. & BCC: ROC-AUC \\\\ \\hline"]
for n in order_c:
    a,b=R["WBCO"]["cv"][n],R["BCC"]["cv"][n]
    r.append(f"{n} & {f(a['acc'][0],3)} $\\pm$ {f(a['acc'][1],3)} & {f(a['auc'][0],3)} & {f(b['acc'][0],3)} $\\pm$ {f(b['acc'][1],3)} & {f(b['auc'][0],3)} \\\\")
T["external"]="\n".join(r)
json.dump(T,open("out/tables.json","w"),indent=1); print(T["stats"]); print(T["hyper"][:600])
