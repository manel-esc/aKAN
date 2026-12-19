"""
Metrics shared by every network.

    classification_metrics(scores, y)   accuracy, balanced accuracy, precision, recall, specificity, F1, MCC, ROC-AUC
    regression_metrics(pred, y)         rmse, r2 (numpy)
    evaluate(model, X, y, task, ...)    the same on a torch model, optionally repeated with device noise
    predict_class(out)                  class from the network output (one node: output > 0; else argmax)
"""
import numpy as np
import torch

REG_METRICS = ['rmse', 'r2']


def predict_class(out):
    """Class from the KAN output: one output node (two classes) -> class 1 if output > 0; otherwise argmax."""
    if out.shape[-1] == 1:
        return (out[..., 0] > 0).long() if torch.is_tensor(out) else (out[..., 0] > 0).astype(np.int64)
    return out.argmax(-1)


CLS_METRICS = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'roc_auc']


def classification_metrics(scores, y, confusion=False):
    """scores: KAN outputs (N, n_out). Binary: precision/recall/F1 of class 1, specificity = recall of class 0,
    MCC, ROC-AUC from the continuous output. More classes: macro averages; no AUC."""
    from scipy.stats import rankdata
    scores, y = np.asarray(scores, float), np.asarray(y).astype(np.int64)
    pred = predict_class(scores)
    K = max(2, scores.shape[1], int(y.max()) + 1)
    cm = np.zeros((K, K), np.int64)
    np.add.at(cm, (y, pred), 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        rec = np.diag(cm) / cm.sum(1)
        prec = np.diag(cm) / cm.sum(0)
        f1c = 2 * prec * rec / (prec + rec)
    nz = lambda v: float(np.nan_to_num(v))
    m = dict(accuracy=float(np.trace(cm) / max(cm.sum(), 1)), balanced_accuracy=float(np.nanmean(rec)))
    if K == 2:
        tn, fp, fn, tp = (float(v) for v in cm.ravel())
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        s = scores[:, 0] if scores.shape[1] == 1 else scores[:, 1] - scores[:, 0]
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        auc = (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
        m.update(precision=nz(prec[1]), recall=nz(rec[1]), specificity=nz(rec[0]), f1=nz(f1c[1]),
                 mcc=float((tp * tn - fp * fn) / den) if den else 0.0, roc_auc=float(auc))
    else:
        t, p_, c, n = cm.sum(1), cm.sum(0), np.trace(cm), cm.sum()
        den = np.sqrt((n ** 2 - (p_ ** 2).sum()) * (n ** 2 - (t ** 2).sum()))
        m.update(precision=nz(np.nanmean(prec)), recall=nz(np.nanmean(rec)), specificity=np.nan,
                 f1=nz(np.nanmean(f1c)), mcc=float((c * n - t @ p_) / den) if den else 0.0, roc_auc=np.nan)
    if confusion:
        m['confusion'] = cm.tolist()
    return m


def evaluate(model, X, y, task, noise=False, repeats=1, full=False):
    """Regression: rmse, r2. Classification: accuracy (+ all CLS_METRICS and the confusion matrix if full).
    With repeats > 1: mean over the repeats, and the std as <metric>_std."""
    model.eval()
    with torch.no_grad():
        outs = torch.stack([model(X, noise=noise) for _ in range(repeats)])
    if task == 'regression':
        p = outs[..., 0]
        rmse = torch.sqrt(((p - y) ** 2).mean(1))
        r2 = 1 - ((p - y) ** 2).mean(1) / y.var()
        return dict(rmse=float(rmse.mean()), rmse_std=float(rmse.std()) if repeats > 1 else 0.0,
                    r2=float(r2.mean()))
    if not full:
        acc = (predict_class(outs) == y).float().mean(1)
        return dict(accuracy=float(acc.mean()), accuracy_std=float(acc.std()) if repeats > 1 else 0.0)
    o, yy = outs.cpu().numpy(), y.cpu().numpy()
    per = [classification_metrics(o[r], yy, confusion=(r == 0)) for r in range(repeats)]
    res = {k: float(np.mean([q[k] for q in per])) for k in CLS_METRICS}
    res.update({k + '_std': float(np.std([q[k] for q in per], ddof=1)) if repeats > 1 else 0.0 for k in CLS_METRICS})
    res['confusion'] = per[0]['confusion']
    return res


def regression_metrics(pred, y):
    """pred (N, 1) or (N,), y (N,)."""
    p = np.asarray(pred, float).reshape(len(y), -1)[:, 0]
    y = np.asarray(y, float)
    return dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), r2=float(1 - np.mean((p - y) ** 2) / np.var(y)))


def task_metrics(pred, y, task):
    """Plain numpy metrics of one prediction (no confusion matrix): used for hardware results."""
    if y is None:
        return {}
    return regression_metrics(pred, y) if task == 'regression' else classification_metrics(pred, y)


def metric_names(task):
    return REG_METRICS if task == 'regression' else CLS_METRICS
