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
from sklearn.metrics import RocCurveDisplay, f1_score, roc_auc_score, roc_curve
from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest
from sklearn.neural_network import MLPClassifier 
from itertools import product
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import validation_curve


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


    #for the report
    scores = pd.Series(selector.scores_, index=Xtr.columns).sort_values(ascending=False)
    print("Highest F-scores:", scores.head(5).round(2))
    print("Lowest F-scores:", scores.tail(3).round(2))

    raw =load_data("datasets/student-mat.csv")
    print("Avg past failures by group:", raw.groupby(raw["G3"]<10)["failures"].mean().round(2))

# featture selection fucntion for report graph using matplotlin
def plot_feature_selection(cv_f1, chosen_k):
    ks = [k for k in cv_f1 if k != "all"]
    f1s = [cv_f1[k] for k in ks]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(ks, f1s, marker="o", label="Top-$k$ features")
    ax.axhline(cv_f1["all"], linestyle="--", color="gray", label="All features")
    ax.scatter([chosen_k], [cv_f1[chosen_k]], s=140, facecolors="none",
               edgecolors="red", linewidths=1.5, zorder=3,
               label=f"Chosen $k$ = {chosen_k}")

    ax.set_xticks(ks)
    ax.set_xlabel("$k$ (number of features kept)")
    ax.set_ylabel("5-fold CV F1")
    ax.set_ylim(0.35, 0.50)
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig("feature_selection.png", dpi=300)

cv_f1 = {5: 0.430, 10: 0.477, 15: 0.383, 20: 0.477, "all": 0.409}
#plot_feature_selection(cv_f1, 20)

def plot_top_features(selector, columns, n=10):
    scores = pd.Series(selector.scores_, index=columns).sort_values(ascending=False)
    top = scores.head(n)[::-1]  # reversed so the largest bar is on top

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.barh(top.index, top.values)
    ax.set_xlabel("ANOVA F-score")
    ax.set_title(f"Top {n} features by F-score")
    fig.tight_layout()
    fig.savefig("feature_fscores.png", dpi=300)

selector = SelectKBest(f_classif, k=20).fit(Xtr, ytr)
plot_top_features(selector, Xtr.columns)

#Online learning
#Train model on starting batch of students
#update model as each new batch arrives

def new_sgd(seed):
    return SGDClassifier(loss="log_loss",average=True, class_weight={0:1,1:2}, random_state=seed)

def online_run(seed, n_batches=5,epochs=10):
    X_train,X_test,y_train,y_test = train_test_split(
        X.values, y.values,test_size=0.3,random_state=seed, stratify=y) #new 70/30 split for this seed

    X_base, X_stream, y_base, y_stream = train_test_split( #split
        X_train, y_train, train_size=0.3,random_state=seed, stratify=y_train)

    online = new_sgd(seed)
    frozen = new_sgd(seed) #learn from base and dont update

    for _ in range(epochs):
        online.partial_fit(X_base, y_base,classes=[0,1]) #.fit to keep what was already known
        frozen.partial_fit(X_base, y_base,classes=[0,1])

    #helpers for scoring
    def auc(model):
        return roc_auc_score(y_test,model.predict_proba(X_test)[:,1])

    def f1(model):
        return f1_score(y_test,model.predict(X_test))

    history=[(f1(online), auc(online))]

    #cut into batches
    for X_batch,y_batch in zip(np.array_split(X_stream, n_batches),
                                np.array_split(y_stream, n_batches)):
        for _ in range(epochs):
            online.partial_fit(X_batch,y_batch)
        history.append((f1(online), auc(online))) #do we need classes=?


    return history,(f1(frozen),auc(frozen))

def online_learning(n_seeds=10):
    runs = [online_run(seed) for seed in range(n_seeds)]

    #pull learning curves and avg across 10 runs.
    curve = np.mean([h for h, _ in runs],axis=0) 
    frozen = np.mean([fz for _, fz in runs],axis=0)

    for i, (f1, auc) in enumerate(curve):
        label = "base" if i==0 else f"batch {i}"
        print(f"{label:<8} F1={f1:.3f} AUC={auc:.3f}")

    print(f"frozen F1={frozen[0]:.3f} AUC={frozen[1]:.3f}")


# matplotlib plot for report
#made in excel!!! 


#Stacking
#base models make predictions... then meta model learns how to combine them

def base_scores(X_fit,y_fit,X_out):
    rf=RandomForest(n_estimators=25, max_depth=5, random_state=42) #25 trees gets us 5 folds and 2 final
    
    rf.fit(X_fit, y_fit.values)

    rf_scores = np.mean([tree.predict(X_out) for tree in rf.trees],axis=0)

    gb=train_gb_pipeline(X_fit, y_fit)

    gb_scores =gb.predict_proba(X_out)[:, 1]

    lr = LogisticRegression(max_iter=1000).fit(X_fit, y_fit)

    lr_scores = lr.predict_proba(X_out)[:, 1]

    return np.column_stack([rf_scores, gb_scores, lr_scores])


def stacking():
    names=["RF","GB","LR"]

    out_of_fold=np.zeros((len(Xtr),len(names)))
    folds=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fit_rows, out_rows in folds.split(Xtr, ytr):
        out_of_fold[out_rows]=base_scores(Xtr.iloc[fit_rows], ytr.iloc[fit_rows],
                                            Xtr.iloc[out_rows])

    meta =LogisticRegression(class_weight="balanced").fit(out_of_fold, ytr)
    print("Meta weights:",dict(zip(names,meta.coef_[0].round(2))))

    test_scores=base_scores(Xtr,ytr,Xte)
    for i, name in enumerate(names):
        report(name, yte, test_scores[:, i])

    stack_scores = meta.predict_proba(test_scores)[:, 1]   
    report("STACK", yte, stack_scores)                     
    return test_scores, stack_scores                      

# stacking plot for report
def plot_stacking(names, f1s, aucs):
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(x - w/2, f1s, w, label="F1")
    ax.bar(x + w/2, aucs, w, label="ROC-AUC")
    ax.set_xticks(x, labels=names)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Test score")
    ax.legend()
    fig.tight_layout()
    fig.savefig("stacking_compare.png", dpi=300)

#plot_stacking(["RF", "GB", "LR", "Stack"],[0.373, 0.418, 0.355, 0.525],[0.677, 0.689, 0.661, 0.683])

def plot_stacking_roc(test_scores, stack_scores, names=("RF", "GB", "LR")):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(yte, test_scores[:, i])
        auc = roc_auc_score(yte, test_scores[:, i])
        ax.plot(fpr, tpr, linewidth=1, alpha=0.55, label=f"{name} (AUC = {auc:.3f})")

    fpr, tpr, _ = roc_curve(yte, stack_scores)
    auc = roc_auc_score(yte, stack_scores)
    ax.plot(fpr, tpr, color="black", linewidth=2, label=f"Stack (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("stacking_roc.png", dpi=300)

def plot_f1_vs_threshold(test_scores, stack_scores, names=("RF", "GB", "LR")):
    thr = np.linspace(0.05, 0.95, 91)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for i, name in enumerate(names):
        ax.plot(thr, [f1_score(yte, test_scores[:, i] >= t) for t in thr],
                linewidth=1, alpha=0.6, label=name)
    ax.plot(thr, [f1_score(yte, stack_scores >= t) for t in thr],
            color="black", linewidth=2, label="Stack")
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("F1")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("stacking_f1_threshold.png", dpi=300)

#Neural Network
# using MLPClassifier from sklearn, which is a feedforward neural network model.
# create a new MLPClassifier with a given random seed for reproducibility


def new_mlp(seed, hidden=(32,), alpha=1e-2): # new MLPClassifier with a given random seed for reproducibility, hidden layer sizes, and regularization strength (alpha). The function returns an instance of the MLPClassifier with the specified parameters.
    return MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha,
                         batch_size=32, max_iter=1000, tol=1e-3,
                         early_stopping=False, random_state=seed)


# neural network function to train and evaluate the MLPClassifier on the student dataset
# cv: cross-validation strategy (StratifiedKFold) to evaluate the model's performance on different subsets of the training data.
def neural_network(n_seeds=10):
    cross_val = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) # 5-fold cross-validation to evaluate the model's performance on different subsets of the training data from sklearn.model_selection.StratifiedKFold. This ensures that each fold has a similar distribution of the target variable (at_risk) as the original dataset.
    #different sizes of hidden layers and regularization strengths to search over. 
    # Each tuple contains a hidden layer size (as a tuple) and a regularization strength (alpha). 
    #The grid includes different configurations of hidden layers and regularization strengths to explore the model's performance across various architectures.
    sizes  = [(16,), (32,), (32, 16), (64, 32), (100,)]
    alphas = [1e-3, 1e-2, 1e-1, 0.1, 0.3, 1, 3, 10]
    grid = list(product(sizes, alphas)) # grid of hyperparameters to search over, including different hidden layer sizes and regularization strengths.

    cv_auc = {} # dictionary to store the mean AUC scores for each combination of hyperparameters

    for hidden, alpha in grid: #loops through the grid of hyperparameters, trains the MLPClassifier using cross-validation, and stores the mean AUC score for each combination of hidden layer sizes and regularization strength.
        cv_auc[(hidden, alpha)] = cross_val_score(
            new_mlp(42, hidden, alpha), Xtr, ytr, cv=cross_val, scoring="roc_auc").mean()
        print(f"hidden={hidden} alpha={alpha}: CV AUC={cv_auc[(hidden, alpha)]:.3f}")

    hidden, alpha = max(cv_auc, key=cv_auc.get) # finds the combination of hyperparameters that yields the highest mean AUC score from the cv_auc dictionary. 
    # The max function is used to retrieve the key (hidden layer size and alpha) corresponding to the maximum value (mean AUC score).
    print("Chosen:", hidden, alpha)

    #final test loop for 
    aucs, f1s = [], [] #2 list for seed scores

    for seed in range(n_seeds): #loop through seeds in range(n_seeds) to train and evaluate the MLPClassifier with the best hyperparameters found in the previous step. 
        # For each seed, a new MLPClassifier is created, trained on the training data, and evaluated on the test data. 
        # The AUC and F1 scores are calculated and stored in the aucs and f1s lists, respectively.
        model = new_mlp(seed, hidden, alpha).fit(Xtr, ytr) #new mlp with best hidden and alpha fit
        p = model.predict_proba(Xte)[:, 1] # seeking predictions 
        aucs.append(roc_auc_score(yte, p)) # add AUC score to aucs list
        f1s.append(f1_score(yte, p >= 0.5)) #add F1 score to f1s list
    print(f"NN  F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}  " 
          f"AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f}")


# sklearn validation_curve function to evaluate the performance of the MLPC across dif alphas

def plot_nn_regularization(hidden=(16,), chosen_alpha=0.1):
    alphas = [1e-3, 1e-2, 1e-1, 0.3, 1, 3, 10]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train, val = validation_curve(new_mlp(42, hidden), Xtr, ytr,
                                  param_name="alpha", param_range=alphas,
                                  cv=cv, scoring="roc_auc")

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for scores, label in [(train, "Training folds"), (val, "Validation folds")]:
        mean, sd = scores.mean(axis=1), scores.std(axis=1)
        ax.semilogx(alphas, mean, marker="o", label=label)
        ax.fill_between(alphas, mean - sd, mean + sd, alpha=0.2)
    ax.axvline(chosen_alpha, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel(r"Regularization strength $\alpha$")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("nn_regularization.png", dpi=300)

########
# Conclusion matplotlib plots for report
def plot_summary():
    names = ["Phase 1\nbaseline (GB)", "Feature\nselection", "Online\nlearning",
             "Stacking", "Neural\nnetwork"]
    f1s  = [0.418, 0.493, 0.475, 0.525, 0.433]
    aucs = [0.689, 0.698, 0.633, 0.683, 0.647]
    f1_err  = [0, 0, 0, 0, 0.037]    # seed std, only where we ran multiple seeds on one split
    auc_err = [0, 0, 0, 0, 0.037]

    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(x - w/2, f1s, w, label="F1", color="#4C72B0")
    ax.bar(x + w/2, aucs, w, label="ROC-AUC", color="#DD8452")

    for xs, vals, errs in [(x - w/2, f1s, f1_err), (x + w/2, aucs, auc_err)]:
        for xi, v, e in zip(xs, vals, errs):
            if e:
                ax.errorbar(xi, v, yerr=e, color="black", capsize=3, linewidth=1)
            ax.text(xi, v + e + 0.012, f"{v:.3f}", ha="center", fontsize=7)

    ax.set_xticks(x, labels=names, fontsize=8)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Test score")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig("final_summary_compare.png", dpi=300)

#test
if __name__=="__main__":
    #print("Feature selection"); feature_selection()
    #print("Online learning"); online_learning()
    #print("Stacking"); stacking()
    #print("Neural network"); neural_network()
    m = new_mlp(0).fit(Xtr, ytr)
    #print(m.n_iter_, roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
    #test_scores, stack_scores = stacking()
    #plot_stacking_roc(test_scores, stack_scores)
    #plot_f1_vs_threshold(test_scores, stack_scores)
    #plot_nn_regularization()
    plot_summary()