"""Local companion for the neural network described in the course report.

This reconstruction is separate from the three classifiers in the original
notebook. Input CSV columns are label (0 or 1) and either text, transcript
or audio_path. Paths are relative to the CSV. Text takes precedence when both
are present. No raw text, recordings or per-call results are exported.

Requirements: numpy, pandas, scikit-learn, matplotlib. Audio also needs
openai-whisper, FFmpeg and a local Whisper model or permission to download
the named model weights. Audio inference runs on this computer.
"""
from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def inputs(csv, whisper_model):
    data = pd.read_csv(csv)
    if "label" not in data:
        raise ValueError("Supply a binary label column")
    source = next((c for c in ("text","transcript","cleaned_text") if c in data), None)
    if source:
        data["text"] = data[source]
    elif "audio_path" in data:
        import whisper
        model=whisper.load_model(whisper_model)
        data["text"]=[model.transcribe(str(csv.parent / str(p)),fp16=False,verbose=None)["text"]
                      for p in data.audio_path]
    else:
        raise ValueError("Supply text, transcript, cleaned_text or audio_path")
    return data[["label","text"]].dropna()


def demo():
    # Artificial vocabulary for testing only. No recordings or real messages.
    return pd.DataFrame([(j%2, ("blue field" if j%2 else "orange garden")+f" sample{j}")
                         for j in range(100)], columns=["label","text"])


def evaluate(data,out,is_demo=False):
    data=data.copy()
    data["text"]=data.text.map(lambda x:re.sub(r"\s+"," ",str(x).lower()).strip())
    data=data.loc[data.text.str.len()>0]
    if set(data.label.unique())!={0,1}:
        raise ValueError("The data must include both 0 and 1 labels")
    if data.groupby("text").label.nunique().max()>1:
        raise ValueError("Resolve duplicate transcripts with conflicting labels")
    data=data.drop_duplicates(subset="text")
    if data.label.value_counts().min()<5:
        raise ValueError("Provide at least five unique examples in each class")
    train,test=train_test_split(data,test_size=.20,random_state=2,stratify=data.label)
    features=TfidfVectorizer(stop_words="english",max_features=5000)
    X=features.fit_transform(train.text)
    X_test=features.transform(test.text)
    # The layer sizes are choices for this reconstruction.
    net=MLPClassifier(hidden_layer_sizes=(64,32), activation="relu",
                      solver="adam",random_state=2,max_iter=350)
    net.fit(X,train.label)
    pred=net.predict(X_test)
    p,r,f,_=precision_recall_fscore_support(test.label,pred,average="binary",zero_division=0)
    metrics=dict(source="synthetic" if is_demo else "local",n_train=len(train),n_test=len(test),
                 accuracy=accuracy_score(test.label,pred),precision=p,recall=r,f1=f)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([metrics]).to_csv(out/"network_metrics.csv",index=False)
    cm=confusion_matrix(test.label,pred,labels=[0,1])
    assert cm.sum()==len(test) and np.isclose(cm.trace()/cm.sum(),metrics["accuracy"])
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    ConfusionMatrixDisplay(cm,display_labels=["Safe","Phishing"]).plot(ax=axes[0],cmap="Blues",colorbar=False)
    axes[0].set_title("Held-out calls")
    axes[1].plot(np.arange(1,len(net.loss_curve_)+1),net.loss_curve_,color="#186c65")
    axes[1].set(xlabel="Epoch",ylabel="Training loss",title="Feedforward network")
    fig.suptitle("Synthetic test only" if is_demo else "Transcript classification")
    fig.tight_layout()
    fig.savefig(out/"network_evaluation.png",dpi=180)
    plt.close(fig)
    print("Saved aggregate metrics and a diagnostic plot in",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",action="store_true")
    source.add_argument("--csv",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--whisper-model",default="base")
    args=parser.parse_args()
    output=args.out or Path("demo_results" if args.demo else "results")
    evaluate(demo() if args.demo else inputs(args.csv,args.whisper_model),output,args.demo)
