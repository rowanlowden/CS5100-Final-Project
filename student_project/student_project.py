# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

from sklearn import tree

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above. 
    if path is None:
        files = [
            Path("student-mat-mini.csv"),
            Path("datasets/student-mat-mini.csv"),
            Path("datasets/student-mat.csv"),
            Path("student-mat.csv"),
            ]
        for file in files:
            if file.exists():
                path = file
                break
        else:
            raise NotImplementedError(
                "load_data() not implemented. No default dataset found. Please provide a path or implement the loading logic."
            )
    return pd.read_csv(path, sep=None, engine="python")

# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    mean_G3 = df['G3'].mean()
    median_absences = df['absences'].median()
    return {"mean_G3": mean_G3, "median_absences": median_absences}


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    # df.corr() computes pairwise correlation of columns, excluding NA/null values.
    return df.corr(numeric_only=True)

def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    #create dataframe copy to avoid modifying original
    df = df.copy()

    #create target column
    target_column = (df['G3'] < 10).astype(int)

    #drop grade columns
    df_no_grades = df.drop(columns=['G1', 'G2', 'G3'])

    #encode categorical variables /impute missing values
    num_cols = df_no_grades.select_dtypes(include="number").columns
    txt_cols = df_no_grades.select_dtypes(exclude="number").columns
    df_no_grades[num_cols] = df_no_grades[num_cols].fillna(df_no_grades[num_cols].median())
    for col in txt_cols:
        df_no_grades[col] = df_no_grades[col].fillna(df_no_grades[col].mode().iloc[0])

    # one-hot encode categorical columns 
    df_no_grades = pd.get_dummies(df_no_grades, columns=txt_cols, drop_first=True)
    
    #scale numeric columns to [0,1]
    for col in num_cols:
        min_val = df_no_grades[col].min()
        max_val = df_no_grades[col].max()
        if max_val > min_val:  # avoid division by zero
            df_no_grades[col] = (df_no_grades[col] - min_val) / (max_val - min_val)
        else:
            df_no_grades[col] = 0.0  # or some constant value if all values are the same
   
    #return df
    df_no_grades['at_risk'] = target_column
    return df_no_grades


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline([("classifier", GradientBoostingClassifier())])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    raise NotImplementedError(
        "train_gb_pipeline() not implemented. Build a pipeline with a 'preprocessor' step and fit it."
    )"""
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer, make_column_selector
    
    preprocessor=ColumnTransformer([("num",MinMaxScaler(), make_column_selector(dtype_include="number"),
        ("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")))])
    
    model=Pipeline([("preprocessor", MinMaxScaler()), ("classifier", GradientBoostingClassifier(random_state=42))])
    model.fit(X_train,y_train)

    return model
    

# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def _gini(self,y):
        if len(y)==0:
            return 0.0
        p=np.bincount(y,minlength=2) /len(y) #if group doesnt have 1s, we guarantee 2 spots
        return 1.0 - np.sum(p**2)

    def _best_split(self,X,y):
        best_feature, best_threshold=None, None
        best_gini =self._gini(y)
        n=len(y)

        for f in range(X.shape[1]):
            for t in np.unique(X[:,f]): #try every distinct value in the column (above)
                left = X[:,f] <= t
                right=~left
                if left.sum()==0 or right.sum()==0:
                    continue
                g= (left.sum() /n)* self._gini(y[left]) + (right.sum()/n) * self._gini(y[right])
                if g <best_gini:
                    best_gini,best_feature,best_threshold=g,f,t
        return best_feature,best_threshold
    
    def _build(self,X,y,depth):
        majority=int(np.bincount(y,minlength=2).argmax()) #most common answer if node becomes leaf
        if (len(np.unique(y))==1 #1 same answer nothing to split
                or len(y)<2 #2 cannot split one studnet
                or (self.max_depth is not None and depth >= self.max_depth)): #3. limit reached
            return {"leaf": True, "value": majority}

        f, t=self._best_split(X,y)
        if f is None:
            return {"leaf": True, "value": majority}
        left=X[:,f]<=t
        return {"leaf": False, "feature": f, "threshold":t,
                "left":self._build(X[left], y[left], depth+1),
                "right": self._build(X[~left],y[~left],depth +1)}


    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree 
        raise NotImplementedError("DecisionTree.fit not implemented (student task)")"""
        #build from root?
        X=np.asarray(X, dtype=float) #plain num array
        y=np.asarray(y, dtype=int)
        self.tree= self._build(X, y,depth=0)
        return self

    def _predict_row(self,row):
        #dana fill in later.. start at root for this fx
        node=self.tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node=node["left"]
            else:
                node = node["right"]

        return node["value"]


    def predict(self, X):
        """Student: implement prediction traversal using self.tree
        raise NotImplementedError("DecisionTree.predict not implemented (student task)")"""
        #return label at every leaf
        X=np.asarray(X,dtype=float)
        return np.array([self._predict_row(row) for row in X])

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        num_students = len(y)
        size_tree = self.sample_size if self.sample_size is not None else num_students
        random_num = np.random.default_rng(self.random_state)

        #holding our trained trees
        self.trees = []
        for _ in range(self.n_estimators):
            idx = random_num.integers(0, num_students, size=size_tree)   # pick rows WITH replacement
            d_tree = DecisionTree(max_depth=self.max_depth)
            d_tree.fit(X[idx], y[idx])
            self.trees.append(d_tree)
        return self #add to forest list

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        # students to predict on each tree, then take majority vote across trees for each student
        X = np.asarray(X, dtype=float)
        # one row of predictions per tree: shape (n_trees, n_students)
        votes = np.array([tree.predict(X) for tree in self.trees])
        # avg across trees, then threshold at 0.5 to get majority vote
        return (votes.mean(axis=0) >= 0.5).astype(int)
