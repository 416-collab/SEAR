import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def sentiment_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mae = float(np.mean(np.abs(y_true - y_pred)))

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])

    mask = y_true != 0

    if mask.any():
        true_nonzero = y_true[mask] > 0
        pred_nonzero = y_pred[mask] > 0
        acc2_nonzero = float(
            accuracy_score(true_nonzero, pred_nonzero)
        )
        f1_nonzero = float(
            f1_score(
                true_nonzero,
                pred_nonzero,
                average="weighted",
                zero_division=0
            )
        )
    else:
        acc2_nonzero = 0.0
        f1_nonzero = 0.0

    true_all = y_true >= 0
    pred_all = y_pred >= 0

    acc2_all = float(
        accuracy_score(true_all, pred_all)
    )

    f1_all = float(
        f1_score(
            true_all,
            pred_all,
            average="weighted",
            zero_division=0
        )
    )

    true_7 = np.clip(np.rint(y_true), -3, 3).astype(int)
    pred_7 = np.clip(np.rint(y_pred), -3, 3).astype(int)

    acc7 = float(
        accuracy_score(true_7, pred_7)
    )

    return {
        "mae": mae,
        "corr": corr,
        "acc2_nonzero": acc2_nonzero,
        "f1_nonzero": f1_nonzero,
        "acc2_all": acc2_all,
        "f1_all": f1_all,
        "acc7": acc7
    }
