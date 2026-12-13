"""Phase 2 for CS 5100 final project
Feature selection - keeps the most meaning columns from phase 1 model, cross validate
Online learning
Stacking
Neural Network
"""


import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

#setup
df =preprocess_data(load_data("datasets/student-mat.csv")) #use full dataset
X = df.drop(columns="at_risk").astype(float) 
y = df["at_risk"]
Xtr, Xte, ytr, yte=train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

def report(name,y_true,scores): #helper for printing F1 and ROC-AUC
    f1= f1_score(y_true,scores>=0.5)
    auc =roc_auc_score(y_true,scores)
    print(f"{name:<12} F1={f1:.3f} AUC={auc:.3f}")


#Feature Selection

def gb_with_top_k(k):
    return Pipeline([("select",SelectKBest(f_classif, k=k)),("gb",GradientBoostingClassifier(random_state=42)),])


#find best k and test
def feature_selection():
    cv =StratifiedKFold(n_splits=5, shuffle=True,random_state=42) #5fold cross validation, 5 groups of 55, train on 4, score on 5
    cv_f1 = {}
    for k in [5, 10, 15, 20, "all"]:
        cv_f1[k]=cross_val_score(gb_with_top_k(k),Xtr,ytr, cv=cv, scoring="f1").mean()
        print(f"k={k}: CV F1={cv_f1[k]:.3f}")

    best_k = max(cv_f1, key=cv_f1.get) #return highest k
    print("Chosen k:", best_k)

    for k in [best_k, "all"]:
        model=gb_with_top_k(k).fit(Xtr, ytr)
        report(f"GB k={k}", yte, model.predict_proba(Xte)[:, 1])

    selector = SelectKBest(f_classif, k=best_k).fit(Xtr, ytr)
    print("Kept:", list(Xtr.columns[selector.get_support()]))

#Online learning

#Stacking

#Neural Network


#test
if __name__=="__main__":
    #
    print("Feature selection"); feature_selection()
