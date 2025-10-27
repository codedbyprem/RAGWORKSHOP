# bias_audit.py
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.feature_selection import mutual_info_classif

def confusion_rates(y_true, y_pred):
    """
    Returns: TP, FP, TN, FN counts
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

def rates_by_group(df, label_col="y_true", pred_col="y_pred", group_col="group"):
    """
    Compute basic rates per group: TPR, FPR, TNR, FNR, positive_rate.
    df: pandas.DataFrame with columns [label_col, pred_col, group_col].
    Returns a dict: group -> rates dict.
    """
    groups = df[group_col].unique().tolist()
    out = {}
    for g in groups:
        sub = df[df[group_col] == g]
        if len(sub) == 0:
            out[g] = None
            continue
        counts = confusion_rates(sub[label_col], sub[pred_col])
        tp = counts["TP"]; fp = counts["FP"]; tn = counts["TN"]; fn = counts["FN"]
        support = tp + fn
        neg = tn + fp
        tpr = tp / support if support > 0 else np.nan  # recall
        fnr = fn / support if support > 0 else np.nan
        fpr = fp / neg if neg > 0 else np.nan
        tnr = tn / neg if neg > 0 else np.nan
        pos_rate = (tp + fp) / (support + neg) if (support + neg) > 0 else np.nan
        out[g] = {
            "TPR": tpr, "FNR": fnr, "FPR": fpr, "TNR": tnr, "positive_rate": pos_rate,
            "TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": len(sub)
        }
    return out

def disparate_impact(df, label_col="y_true", pred_col="y_pred", group_col="group", 
                     reference_group=None):
    """
    Disparate impact ratio = positive_rate(group) / positive_rate(reference_group).
    By default, reference_group is the majority group.
    """
    by = rates_by_group(df, label_col, pred_col, group_col)
    if reference_group is None:
        # choose largest group as reference
        counts = {g: by[g]["n"] for g in by if by[g] is not None}
        reference_group = max(counts, key=counts.get)
    ref_pr = by[reference_group]["positive_rate"]
    ratios = {}
    for g in by:
        pr = by[g]["positive_rate"]
        ratios[g] = pr / ref_pr if (ref_pr not in [0, None, np.nan]) else np.nan
    return reference_group, ref_pr, ratios

def equalized_odds_diff(df, label_col="y_true", pred_col="y_pred", group_col="group"):
    """
    Returns difference in TPR and FPR between groups (max - min) to show disparity.
    """
    by = rates_by_group(df, label_col, pred_col, group_col)
    tprs = [v["TPR"] for v in by.values() if v is not None]
    fprs = [v["FPR"] for v in by.values() if v is not None]
    return {"TPR_range": (min(tprs), max(tprs), max(tprs) - min(tprs)),
            "FPR_range": (min(fprs), max(fprs), max(fprs) - min(fprs)),
            "per_group": by}

def proxy_feature_detection(df_features, protected_col, top_k=10):
    """
    Heuristic: compute mutual information between each feature and the protected attribute.
    High MI may indicate a proxy. Returns top_k features by MI score.
    df_features: DataFrame including features + protected_col.
    """
    X = df_features.drop(columns=[protected_col])
    y = df_features[protected_col].astype('category').cat.codes.values
    # mutual_info_classif works with numeric/categorical encoded features
    mi = mutual_info_classif(X.fillna(0), y, discrete_features='auto', random_state=0)
    mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)
    return mi_series.head(top_k)

    # model_guardian.py
import pandas as pd
import numpy as np
import time
import csv
from pathlib import Path
from bias_audit import rates_by_group, disparate_impact, equalized_odds_diff

class ModelGuardian:
    def __init__(self, model_predict_fn, threshold=0.5, protected_col="group",
                 audit_thresholds=None, audit_log_path="audit_log.csv"):
        """
        model_predict_fn: function(X) -> probabilities (or score). Must be vectorized.
        threshold: default cutoff for positive decision
        protected_col: metadata column name used for group-aware checks
        audit_thresholds: dictionary controlling what triggers an alert, e.g.:
            {"disparate_impact_ratio": 0.8, "tpr_gap": 0.05, "min_group_size": 30}
        """
        self.model_predict_fn = model_predict_fn
        self.threshold = threshold
        self.protected_col = protected_col
        if audit_thresholds is None:
            audit_thresholds = {"disparate_impact_ratio": 0.8, "tpr_gap": 0.05, "min_group_size": 25}
        self.audit_thresholds = audit_thresholds
        self.audit_log_path = Path(audit_log_path)
        if not self.audit_log_path.exists():
            # header
            with open(self.audit_log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "event_type", "details"])

    def log_event(self, event_type, details):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        with open(self.audit_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, event_type, str(details)])
        print(f"[AUDIT] {timestamp} | {event_type} | {details}")

    def predict_and_guard(self, X_df, metadata_df=None, human_review_fn=None):
        """
        Make predictions for X_df (pandas DataFrame features).
        metadata_df (optional): DataFrame aligned row-wise, containing protected_col and any ids.
        human_review_fn(optional): function(row_features, metadata) -> manual decision
        Returns DataFrame with predictions, scores, and flags.
        """
        probs = self.model_predict_fn(X_df)
        if len(probs.shape) == 2:
            # assume probabilities for positive class are in column 1
            probs = probs[:, 1]
        preds = (probs >= self.threshold).astype(int)

        # build output DF
        out = X_df.copy().reset_index(drop=True)
        out["_score"] = probs
        out["_pred"] = preds
        if metadata_df is not None:
            meta = metadata_df.reset_index(drop=True)
            out = pd.concat([out, meta], axis=1, sort=False)
        else:
            out[self.protected_col] = "unknown"

        # Flagging: low-confidence or high-impact negative predictions get human review
        out["_flag_for_human"] = False
        # Example: flag if score within [threshold-0.06, threshold+0.06] or negative on high-impact case
        conf_margin = 0.06
        out["_flag_for_human"] = ((out["_score"] >= (self.threshold - conf_margin)) &
                                  (out["_score"] <= (self.threshold + conf_margin)))

        # Additional flag: if model denies (pred=0) but score close to threshold and protected group
        denom = (out[self.protected_col] != "unknown")
        out.loc[denom & (out["_pred"] == 0) & (out["_score"] >= (self.threshold - 0.1)),
                "_flag_for_human"] = True

        # If human_review_fn provided, process flagged cases
        if human_review_fn is not None:
            flagged_idx = out[out["_flag_for_human"]].index
            for i in flagged_idx:
                row = out.loc[i]
                decision, note = human_review_fn(row.drop(labels=["_score","_pred","_flag_for_human"]), row.to_dict())
                self.log_event("human_review", {"index": int(i), "decision": int(decision), "note": note})
                out.at[i, "_pred"] = int(decision)
                out.at[i, "_human_note"] = note

        return out

    def run_batch_audit(self, df_with_labels, label_col="y_true", pred_col="_pred", group_col=None):
        """
        df_with_labels: DataFrame including true labels and predictions plus group field.
        Runs metrics and triggers alerts if thresholds exceeded.
        """
        if group_col is None:
            group_col = self.protected_col
        # compute metrics
        tgroup, ref_pr, ratios = disparate_impact(df_with_labels, label_col=label_col,
                                                  pred_col=pred_col, group_col=group_col)
        eq = equalized_odds_diff(df_with_labels, label_col=label_col, pred_col=pred_col, group_col=group_col)
        # log results
        audit_details = {
            "disparate_impact_ratios": ratios,
            "reference_group": tgroup,
            "equalized_odds": eq
        }
        self.log_event("batch_audit", audit_details)

        # check thresholds
        di_thresh = self.audit_thresholds.get("disparate_impact_ratio", 0.8)
        min_group_size = self.audit_thresholds.get("min_group_size", 25)
        tpr_gap_thresh = self.audit_thresholds.get("tpr_gap", 0.05)

        # identify groups below DI threshold
        problematic = []
        for g, r in ratios.items():
            if df_with_labels[df_with_labels[group_col] == g].shape[0] < min_group_size:
                continue
            if r < di_thresh:
                problematic.append((g, r))

        tpr_gap = eq["TPR_range"][2]
        if len(problematic) > 0 or tpr_gap > tpr_gap_thresh:
            details = {
                "problematic_groups": problematic,
                "tpr_gap": tpr_gap,
                "full_eq": eq
            }
            self.log_event("fairness_alert", details)
            # suggested mitigation steps (not automatic destructive changes)
            mitigation = {
                "suggested_actions": [
                    "human-in-loop for flagged cases",
                    "retrain with reweighting or targeted oversampling",
                    "investigate proxy features",
                    "independent third-party audit",
                    "temporary adjustment of thresholds for affected groups"
                ]
            }
            self.log_event("mitigation_suggestions", mitigation)
            return {"status": "alert", "details": details, "mitigation": mitigation}
        return {"status": "ok", "details": audit_details}

        # monitor_and_mitigate.py
import numpy as np
import pandas as pd
from bias_audit import rates_by_group
from model_guardian import ModelGuardian

def adjust_group_thresholds(df_with_scores, label_col="y_true", score_col="_score",
                            group_col="group", base_threshold=0.5, target_tpr_increase=0.05):
    """
    Heuristic: compute per-group thresholds to bring TPR up for disadvantaged groups.
    This is a simplistic approach (post-processing / fairness-through-thresholds).
    Returns dict: group -> new_threshold
    """
    groups = df_with_scores[group_col].unique()
    new_thresholds = {}
    # For each group, find threshold that achieves TPR close to reference
    all_rates = rates_by_group(df_with_scores, label_col=label_col, pred_col="_pred", group_col=group_col)
    # reference TPR as max across groups (or mean) — choose fairness policy
    tprs = {g: all_rates[g]["TPR"] if all_rates[g] else 0.0 for g in all_rates}
    target_tpr = max(v for v in tprs.values() if v is not None)  # try to match best group
    for g in groups:
        group_df = df_with_scores[df_with_scores[group_col] == g]
        if group_df.empty:
            new_thresholds[g] = base_threshold
            continue
        # search for threshold in [0.0, 1.0] that yields TPR >= target_tpr - small_margin
        thresholds = np.linspace(0.0, 1.0, 101)
        best_t = base_threshold
        best_diff = float("inf")
        for t in thresholds:
            pred = (group_df[score_col] >= t).astype(int)
            tp = int(((pred == 1) & (group_df[label_col] == 1)).sum())
            fn = int(((pred == 0) & (group_df[label_col] == 1)).sum())
            support = tp + fn
            tpr = tp / support if support > 0 else 0.0
            diff = abs(tpr - target_tpr)
            # prefer thresholds that reduce gap but not blow up FPR too much; simple heuristic
            if diff < best_diff:
                best_diff = diff
                best_t = t
        new_thresholds[g] = float(best_t)
    return new_thresholds

    # demo.py (combine pieces here in a notebook cell)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# --- create synthetic biased dataset ---
np.random.seed(0)
N = 2000
# features
X1 = np.random.normal(size=N)
X2 = np.random.normal(size=N)
# protected group (0 majority, 1 minority)
group = np.random.choice([0,1], size=N, p=[0.8, 0.2])
# base risk score influenced by X1, X2
base = 0.5*X1 - 0.25*X2
# add group effect to create bias in labels: minority labelled less likely to be positive
# (simulating historical bias in label)
y_prob = 1/(1 + np.exp(-(base - 0.6*group)))  # shifting minority downwards
y = (np.random.rand(N) < y_prob).astype(int)

df = pd.DataFrame({"x1": X1, "x2": X2, "group": group, "y": y})

# Train a simple model that will learn from biased labels
X = df[["x1","x2"]]
y = df["y"]
X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(X, y, df["group"], test_size=0.4, random_state=0)

model = LogisticRegression(solver="liblinear")
model.fit(X_train, y_train)

# Model prediction function expected by guardian
def model_predict_fn(X_df):
    return model.predict_proba(X_df)

# Wrap guardian
from model_guardian import ModelGuardian
guardian = ModelGuardian(model_predict_fn, threshold=0.5, protected_col="group")

# Create test DataFrame with metadata
meta = pd.DataFrame({"group": g_test.values})
pred_df = guardian.predict_and_guard(X_test.reset_index(drop=True), metadata_df=meta, human_review_fn=None)

# Add true labels column for audit
pred_df["y_true"] = y_test.reset_index(drop=True)

# Run batch audit
res = guardian.run_batch_audit(pred_df, label_col="y_true", pred_col="_pred", group_col="group")
print("Audit result:", res)

# If alert, compute adjusted thresholds (simple mitigation suggestion)
from monitor_and_mitigate import adjust_group_thresholds
if res["status"] == "alert":
    # compute thresholds using the scores & true labels
    # first, ensure score & label are present
    pred_df = pred_df.rename(columns={"_score":"score"})
    # create _pred column according to base threshold for initial computation
    pred_df["_pred"] = (pred_df["score"] >= guardian.threshold).astype(int)
    new_thresholds = adjust_group_thresholds(pred_df.rename(columns={"score":"_score", "group":"group", "y_true":"y_true"}),
                                             label_col="y_true", score_col="_score", group_col="group", base_threshold=guardian.threshold)
    print("Suggested per-group thresholds (mitigation):", new_thresholds)

    # demo.py (combine pieces here in a notebook cell)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# --- create synthetic biased dataset ---
np.random.seed(0)
N = 2000
# features
X1 = np.random.normal(size=N)
X2 = np.random.normal(size=N)
# protected group (0 majority, 1 minority)
group = np.random.choice([0,1], size=N, p=[0.8, 0.2])
# base risk score influenced by X1, X2
base = 0.5*X1 - 0.25*X2
# add group effect to create bias in labels: minority labelled less likely to be positive
# (simulating historical bias in label)
y_prob = 1/(1 + np.exp(-(base - 0.6*group)))  # shifting minority downwards
y = (np.random.rand(N) < y_prob).astype(int)

df = pd.DataFrame({"x1": X1, "x2": X2, "group": group, "y": y})

# Train a simple model that will learn from biased labels
X = df[["x1","x2"]]
y = df["y"]
X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(X, y, df["group"], test_size=0.4, random_state=0)

model = LogisticRegression(solver="liblinear")
model.fit(X_train, y_train)

# Model prediction function expected by guardian
def model_predict_fn(X_df):
    return model.predict_proba(X_df)

# Wrap guardian
from model_guardian import ModelGuardian
guardian = ModelGuardian(model_predict_fn, threshold=0.5, protected_col="group")

# Create test DataFrame with metadata
meta = pd.DataFrame({"group": g_test.values})
pred_df = guardian.predict_and_guard(X_test.reset_index(drop=True), metadata_df=meta, human_review_fn=None)

# Add true labels column for audit
pred_df["y_true"] = y_test.reset_index(drop=True)

# Run batch audit
res = guardian.run_batch_audit(pred_df, label_col="y_true", pred_col="_pred", group_col="group")
print("Audit result:", res)

# If alert, compute adjusted thresholds (simple mitigation suggestion)
from monitor_and_mitigate import adjust_group_thresholds
if res["status"] == "alert":
    # compute thresholds using the scores & true labels
    # first, ensure score & label are present
    pred_df = pred_df.rename(columns={"_score":"score"})
    # create _pred column according to base threshold for initial computation
    pred_df["_pred"] = (pred_df["score"] >= guardian.threshold).astype(int)
    new_thresholds = adjust_group_thresholds(pred_df.rename(columns={"score":"_score", "group":"group", "y_true":"y_true"}),
                                             label_col="y_true", score_col="_score", group_col="group", base_threshold=guardian.threshold)
    print("Suggested per-group thresholds (mitigation):", new_thresholds)

    