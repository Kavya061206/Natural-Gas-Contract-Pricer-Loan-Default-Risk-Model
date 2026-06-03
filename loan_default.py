import sys
import os
import csv
import math
import random
from collections import defaultdict


# ────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ────────────────────────────────────────────────────────────────────────────

FEATURES = [
    "credit_lines_outstanding",
    "loan_amt_outstanding",
    "total_debt_outstanding",
    "income",
    "years_employed",
    "fico_score",
]
TARGET = "default"


def load_data(filepath: str):
    X, y = [], []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                features = [float(row[feat]) for feat in FEATURES]
                label    = int(row[TARGET])
                X.append(features)
                y.append(label)
            except (ValueError, KeyError):
                continue
    return X, y


def train_test_split(X, y, test_size=0.2, seed=42):
    random.seed(seed)
    data   = list(zip(X, y))
    random.shuffle(data)
    split  = int(len(data) * (1 - test_size))
    train  = data[:split]
    test   = data[split:]
    Xtr, ytr = zip(*train)
    Xte, yte = zip(*test)
    return list(Xtr), list(ytr), list(Xte), list(yte)


# ────────────────────────────────────────────────────────────────────────────
# 2.  FEATURE SCALING (StandardScaler — needed for Logistic Regression)
# ────────────────────────────────────────────────────────────────────────────

class StandardScaler:
    def fit(self, X):
        n_feat  = len(X[0])
        self.mu = [sum(row[j] for row in X) / len(X) for j in range(n_feat)]
        self.sd = []
        for j in range(n_feat):
            var = sum((row[j] - self.mu[j]) ** 2 for row in X) / len(X)
            self.sd.append(math.sqrt(var) if var > 0 else 1.0)
        return self

    def transform(self, X):
        return [[(row[j] - self.mu[j]) / self.sd[j]
                 for j in range(len(row))] for row in X]

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ────────────────────────────────────────────────────────────────────────────
# 3.  MODEL 1: LOGISTIC REGRESSION  (gradient descent, pure Python)
# ────────────────────────────────────────────────────────────────────────────

def sigmoid(z):
    z = max(-500, min(500, z))          # clamp to avoid overflow
    return 1.0 / (1.0 + math.exp(-z))


class LogisticRegression:
    def __init__(self, lr=0.1, epochs=200, reg=0.01):
        self.lr     = lr
        self.epochs = epochs
        self.reg    = reg          # L2 regularisation

    def fit(self, X, y):
        n, p   = len(X), len(X[0])
        self.w = [0.0] * p
        self.b = 0.0
        for _ in range(self.epochs):
            dw = [0.0] * p
            db = 0.0
            for xi, yi in zip(X, y):
                pred = sigmoid(sum(self.w[j] * xi[j] for j in range(p)) + self.b)
                err  = pred - yi
                for j in range(p):
                    dw[j] += err * xi[j]
                db += err
            for j in range(p):
                self.w[j] -= self.lr * (dw[j] / n + self.reg * self.w[j])
            self.b -= self.lr * db / n
        return self

    def predict_proba(self, X):
        p = len(X[0])
        return [sigmoid(sum(self.w[j] * xi[j] for j in range(p)) + self.b)
                for xi in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


# ────────────────────────────────────────────────────────────────────────────
# 4.  MODEL 2: DECISION TREE  (CART with Gini impurity, pure Python)
# ────────────────────────────────────────────────────────────────────────────

def gini(labels):
    if not labels:
        return 0.0
    n   = len(labels)
    pos = sum(labels) / n
    return 1.0 - pos ** 2 - (1 - pos) ** 2


def best_split(X, y, max_features=None):
    n_feat = len(X[0])
    feat_idx = list(range(n_feat))
    if max_features and max_features < n_feat:
        feat_idx = random.sample(feat_idx, max_features)
    best_gain, best_feat, best_thresh = -1, None, None
    base_gini = gini(y)
    for j in feat_idx:
        values = sorted(set(row[j] for row in X))
        thresholds = [(values[i] + values[i+1]) / 2 for i in range(len(values)-1)]
        for thresh in thresholds:
            left_y  = [y[i] for i in range(len(X)) if X[i][j] <= thresh]
            right_y = [y[i] for i in range(len(X)) if X[i][j] >  thresh]
            if not left_y or not right_y:
                continue
            gain = (base_gini
                    - len(left_y)  / len(y) * gini(left_y)
                    - len(right_y) / len(y) * gini(right_y))
            if gain > best_gain:
                best_gain, best_feat, best_thresh = gain, j, thresh
    return best_feat, best_thresh


class DecisionTreeNode:
    def __init__(self):
        self.feat     = None
        self.thresh   = None
        self.left     = None
        self.right    = None
        self.is_leaf  = False
        self.prob     = None     # P(default=1) at leaf


def build_tree(X, y, depth=0, max_depth=6, min_samples=20, max_features=None):
    node = DecisionTreeNode()
    if len(y) < min_samples or depth >= max_depth or len(set(y)) == 1:
        node.is_leaf = True
        node.prob    = sum(y) / len(y) if y else 0.0
        return node
    feat, thresh = best_split(X, y, max_features)
    if feat is None:
        node.is_leaf = True
        node.prob    = sum(y) / len(y)
        return node
    node.feat   = feat
    node.thresh = thresh
    left_idx  = [i for i in range(len(X)) if X[i][feat] <= thresh]
    right_idx = [i for i in range(len(X)) if X[i][feat] >  thresh]
    node.left  = build_tree([X[i] for i in left_idx],  [y[i] for i in left_idx],
                             depth+1, max_depth, min_samples, max_features)
    node.right = build_tree([X[i] for i in right_idx], [y[i] for i in right_idx],
                             depth+1, max_depth, min_samples, max_features)
    return node


def tree_predict_proba_one(node, x):
    while not node.is_leaf:
        node = node.left if x[node.feat] <= node.thresh else node.right
    return node.prob


class DecisionTree:
    def __init__(self, max_depth=6, min_samples=20):
        self.max_depth   = max_depth
        self.min_samples = min_samples
        self.root        = None

    def fit(self, X, y):
        self.root = build_tree(X, y, max_depth=self.max_depth,
                               min_samples=self.min_samples)
        return self

    def predict_proba(self, X):
        return [tree_predict_proba_one(self.root, x) for x in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


# ────────────────────────────────────────────────────────────────────────────
# 5.  MODEL 3: RANDOM FOREST  (bagged decision trees, pure Python)
# ────────────────────────────────────────────────────────────────────────────

class RandomForest:
    def __init__(self, n_trees=50, max_depth=6, min_samples=20, max_features=4, seed=42):
        self.n_trees     = n_trees
        self.max_depth   = max_depth
        self.min_samples = min_samples
        self.max_features = max_features
        self.seed        = seed
        self.trees       = []

    def fit(self, X, y):
        random.seed(self.seed)
        n = len(X)
        for t in range(self.n_trees):
            # Bootstrap sample
            indices = [random.randint(0, n-1) for _ in range(n)]
            Xb = [X[i] for i in indices]
            yb = [y[i] for i in indices]
            tree = build_tree(Xb, yb, max_depth=self.max_depth,
                              min_samples=self.min_samples,
                              max_features=self.max_features)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        # Average probability across all trees
        all_probs = [[tree_predict_proba_one(t, x) for x in X] for t in self.trees]
        return [sum(all_probs[t][i] for t in range(self.n_trees)) / self.n_trees
                for i in range(len(X))]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


# ────────────────────────────────────────────────────────────────────────────
# 6.  EVALUATION METRICS
# ────────────────────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred, y_prob):
    n   = len(y_true)
    tp  = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn  = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp  = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn  = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    accuracy  = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    # ROC-AUC (trapezoidal)
    pairs = sorted(zip(y_prob, y_true), reverse=True)
    auc, tp_c, fp_c = 0.0, 0, 0
    pos = sum(y_true)
    neg = n - pos
    for _, label in pairs:
        if label == 1:
            tp_c += 1
        else:
            fp_c += 1
            auc  += tp_c
    auc = auc / (pos * neg) if (pos * neg) > 0 else 0.5
    return {"accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "auc": auc,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


# ────────────────────────────────────────────────────────────────────────────
# 7.  EXPECTED LOSS FUNCTION  (main deliverable)
# ────────────────────────────────────────────────────────────────────────────

RECOVERY_RATE = 0.10
LGD           = 1.0 - RECOVERY_RATE   # Loss Given Default = 0.90


def expected_loss(
    credit_lines_outstanding: float,
    loan_amt_outstanding:     float,
    total_debt_outstanding:   float,
    income:                   float,
    years_employed:           float,
    fico_score:               float,
    model,                            # trained model with predict_proba()
    scaler=None,                      # StandardScaler (required for LR)
    recovery_rate: float = RECOVERY_RATE,
) -> dict:
    """
    Compute the probability of default and expected loss for a single loan.

    Parameters
    ----------
    credit_lines_outstanding : number of open credit lines
    loan_amt_outstanding     : current outstanding loan balance ($)
    total_debt_outstanding   : total debt across all facilities ($)
    income                   : borrower annual income ($)
    years_employed           : years at current employer
    fico_score               : FICO credit score
    model                    : a trained LogisticRegression, DecisionTree, or RandomForest
    scaler                   : StandardScaler fitted on training data (pass None for tree models)
    recovery_rate            : fraction recovered on default (default 10%)

    Returns
    -------
    dict with keys:
        pd             – probability of default (0–1)
        lgd            – loss given default (1 – recovery_rate)
        ead            – exposure at default (= loan_amt_outstanding)
        expected_loss  – EL = PD × LGD × EAD ($)
    """
    lgd = 1.0 - recovery_rate
    ead = loan_amt_outstanding

    x = [[credit_lines_outstanding,
          loan_amt_outstanding,
          total_debt_outstanding,
          income,
          years_employed,
          fico_score]]

    if scaler is not None:
        x = scaler.transform(x)

    pd_val = model.predict_proba(x)[0]
    el     = pd_val * lgd * ead

    return {
        "pd":            round(pd_val, 6),
        "lgd":           round(lgd,    4),
        "ead":           round(ead,    2),
        "expected_loss": round(el,     2),
    }


# ────────────────────────────────────────────────────────────────────────────
# 8.  REPORTING HELPERS
# ────────────────────────────────────────────────────────────────────────────

W = 64

def section(title):
    print(f"\n{'═' * W}")
    print(f"  {title}")
    print(f"{'═' * W}")


def print_metrics(name, metrics):
    print(f"\n  ── {name}")
    print(f"     Accuracy  : {metrics['accuracy']:.4f}")
    print(f"     Precision : {metrics['precision']:.4f}")
    print(f"     Recall    : {metrics['recall']:.4f}")
    print(f"     F1 Score  : {metrics['f1']:.4f}")
    print(f"     ROC-AUC   : {metrics['auc']:.4f}")
    print(f"     Confusion  TP={metrics['tp']}  TN={metrics['tn']}"
          f"  FP={metrics['fp']}  FN={metrics['fn']}")


def print_el(label, result):
    print(f"\n  {label}")
    print(f"    PD (prob of default) : {result['pd']:.4%}")
    print(f"    LGD                  : {result['lgd']:.0%}")
    print(f"    EAD (loan balance)   : ${result['ead']:>10,.2f}")
    print(f"    Expected Loss        : ${result['expected_loss']:>10,.2f}")


# ────────────────────────────────────────────────────────────────────────────
# 9.  MAIN
# ────────────────────────────────────────────────────────────────────────────

def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Task_3_and_4_Loan_Data.csv"
    if not os.path.exists(filepath):
        print(f"[Error] File not found: {filepath}")
        sys.exit(1)

    print(f"\nLoading data from: {filepath}")
    X, y = load_data(filepath)
    print(f"Loaded {len(X)} records  |  defaults: {sum(y)} ({sum(y)/len(y):.1%})")

    Xtr, ytr, Xte, yte = train_test_split(X, y, test_size=0.2)
    print(f"Train: {len(Xtr)}  |  Test: {len(Xte)}")

    # ── Scale features for Logistic Regression
    scaler = StandardScaler()
    Xtr_s  = scaler.fit_transform(Xtr)
    Xte_s  = scaler.transform(Xte)

    # ── Train models
    section("TRAINING MODELS")

    print("\n  [1/3] Logistic Regression ...", end=" ", flush=True)
    lr_model = LogisticRegression(lr=0.1, epochs=300, reg=0.01)
    lr_model.fit(Xtr_s, ytr)
    print("done")

    print("  [2/3] Decision Tree ...", end=" ", flush=True)
    dt_model = DecisionTree(max_depth=7, min_samples=15)
    dt_model.fit(Xtr, ytr)
    print("done")

    print("  [3/3] Random Forest (50 trees) ...", end=" ", flush=True)
    rf_model = RandomForest(n_trees=50, max_depth=7, min_samples=15, max_features=4)
    rf_model.fit(Xtr, ytr)
    print("done")

    # ── Evaluate
    section("MODEL EVALUATION ON HELD-OUT TEST SET")

    lr_pred  = lr_model.predict(Xte_s)
    lr_prob  = lr_model.predict_proba(Xte_s)
    lr_metrics = evaluate(yte, lr_pred, lr_prob)
    print_metrics("Logistic Regression", lr_metrics)

    dt_pred  = dt_model.predict(Xte)
    dt_prob  = dt_model.predict_proba(Xte)
    dt_metrics = evaluate(yte, dt_pred, dt_prob)
    print_metrics("Decision Tree", dt_metrics)

    rf_pred  = rf_model.predict(Xte)
    rf_prob  = rf_model.predict_proba(Xte)
    rf_metrics = evaluate(yte, rf_pred, rf_prob)
    print_metrics("Random Forest", rf_metrics)

    # Determine best model by AUC
    best_name, best_model, best_scaler = max(
        [("Logistic Regression", lr_model, scaler),
         ("Decision Tree",       dt_model, None),
         ("Random Forest",       rf_model, None)],
        key=lambda t: evaluate(yte,
                               t[1].predict(Xte_s if t[2] else Xte),
                               t[1].predict_proba(Xte_s if t[2] else Xte))["auc"]
    )
    print(f"\n  ★  Best model by AUC: {best_name}")

    # ── Comparative summary table
    section("COMPARATIVE SUMMARY")
    print(f"\n  {'Model':<22} {'Accuracy':>9} {'F1':>8} {'AUC':>8}")
    print(f"  {'─'*22} {'─'*9} {'─'*8} {'─'*8}")
    for name, m in [("Logistic Regression", lr_metrics),
                    ("Decision Tree",       dt_metrics),
                    ("Random Forest",       rf_metrics)]:
        star = " ★" if name == best_name else ""
        print(f"  {name:<22} {m['accuracy']:>9.4f} {m['f1']:>8.4f} {m['auc']:>8.4f}{star}")

    # ── Expected Loss demo — sample borrowers
    section("EXPECTED LOSS — SAMPLE BORROWERS  (Recovery Rate = 10%)")

    test_cases = [
        {
            "label": "Low-risk borrower (high income, good FICO, no credit lines)",
            "credit_lines_outstanding": 0,
            "loan_amt_outstanding":     5000.0,
            "total_debt_outstanding":   2000.0,
            "income":                   95000.0,
            "years_employed":           6,
            "fico_score":               750,
        },
        {
            "label": "Medium-risk borrower (moderate income, average FICO)",
            "credit_lines_outstanding": 2,
            "loan_amt_outstanding":     8000.0,
            "total_debt_outstanding":   15000.0,
            "income":                   55000.0,
            "years_employed":           3,
            "fico_score":               620,
        },
        {
            "label": "High-risk borrower (low income, many credit lines, low FICO)",
            "credit_lines_outstanding": 5,
            "loan_amt_outstanding":     4500.0,
            "total_debt_outstanding":   28000.0,
            "income":                   30000.0,
            "years_employed":           1,
            "fico_score":               540,
        },
        {
            "label": "Edge case: very high income but high debt load",
            "credit_lines_outstanding": 4,
            "loan_amt_outstanding":     12000.0,
            "total_debt_outstanding":   35000.0,
            "income":                   120000.0,
            "years_employed":           2,
            "fico_score":               580,
        },
    ]

    print(f"\n  Results from best model ({best_name}):")
    for tc in test_cases:
        label = tc.pop("label")
        result = expected_loss(**tc, model=best_model, scaler=best_scaler)
        print_el(label, result)

    print(f"\n{'═' * W}")
    print("  ANALYSIS COMPLETE")
    print(f"{'═' * W}\n")


if __name__ == "__main__":
    main()