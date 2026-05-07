"""Random Forest point-cloud classifier."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def train_and_predict(features: np.ndarray, true_labels: np.ndarray, seed: int = RANDOM_SEED):
    """
    Train RF on a stratified split, predict the full cloud.

    Returns
    -------
    clf            : trained RandomForestClassifier
    pred_labels    : (N,) int32 — predictions for entire cloud
    report         : classification_report string
    feat_imp       : (n_features,) feature importance array
    overall_acc    : float
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        features, true_labels,
        test_size=RF_TEST_SIZE,
        random_state=seed,
        stratify=true_labels,
    )

    clf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        n_jobs=-1,
        random_state=seed,
        class_weight="balanced",
    )
    clf.fit(X_tr, y_tr)

    y_pred_te   = clf.predict(X_te)
    target_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]
    report       = classification_report(y_te, y_pred_te, target_names=target_names)
    overall_acc  = float(accuracy_score(y_te, y_pred_te))

    pred_labels  = clf.predict(features).astype(np.int32)

    return clf, pred_labels, report, clf.feature_importances_, overall_acc
