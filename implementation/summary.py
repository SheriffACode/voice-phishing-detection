"""Evaluate numeric URL features without exposing messages or recordings."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

def main(out):
    table=pd.read_csv("data/urldataset.csv")
    X=table.drop(columns=["index","Result"])
    y=table["Result"]
    assert set(y)=={-1,1} and X.isin([-1,0,1]).all().all()
    groups=pd.util.hash_pandas_object(X,index=False)
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(X,y,groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    rows=[]
    for name,model in [("Random forest",RandomForestClassifier(n_estimators=100,random_state=42)),("Decision tree",DecisionTreeClassifier(max_depth=3,random_state=42)),("KNN",KNeighborsClassifier(n_neighbors=5))]:
        model.fit(X.iloc[train],y.iloc[train])
        pred=model.predict(X.iloc[test])
        p,r,f,_=precision_recall_fscore_support(y.iloc[test],pred,average="binary",pos_label=-1,zero_division=0)
        tn,fp,fn,tp=confusion_matrix(y.iloc[test],pred,labels=[1,-1]).ravel()
        rows.append([name,len(train),len(test),accuracy_score(y.iloc[test],pred),p,r,f,tn,fp,fn,tp])
    result=pd.DataFrame(rows,columns=["model","train","test","accuracy","precision","recall","f1","tn","fp","fn","tp"])
    result.to_csv(out/"url_grouped.csv",index=False)
    scores=pd.read_csv("data/reported_scores.csv")
    fig,axs=plt.subplots(1,3,figsize=(11,3.9),sharey=True)
    for ax,(channel,part) in zip(axs,scores.groupby("channel",sort=False)):
        bars=ax.bar(np.arange(len(part)),part.accuracy,color=["#0b746e" if v==part.accuracy.max() else "#506b89" for v in part.accuracy])
        ax.bar_label(bars,fmt="%.2f%%",fontsize=9,padding=3)
        ax.set_xticks(range(len(part)),part.model,rotation=22,ha="right")
        ax.set_ylim(0,113)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_title(channel,loc="left",weight="bold",color="#173450")
    axs[0].set_ylabel("Reported accuracy (%)")
    fig.suptitle("Summer 2025   |   Results reported by the project team",weight="bold")
    fig.tight_layout()
    fig.savefig(out/"reported.png",dpi=135)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.8))
    result.set_index("model")[["precision","recall","f1"]].plot.bar(ax=ax,rot=0,color=["#0b746e","#456887","#cf6b36"])
    ax.set(ylim=(0,1.12),xlabel="",title="New evaluation on held-out URL feature patterns")
    ax.legend(ncol=3,loc="lower center")
    fig.tight_layout()
    fig.savefig(out/"url_grouped.png",dpi=130)
    plt.close(fig)
    print(result.to_string(index=False))
