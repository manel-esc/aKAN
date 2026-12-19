"""Training helpers shared by every network: device choice and the loss (incl. class weights)."""
import numpy as np
import torch
import torch.nn as nn


def select_device(name='auto'):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def make_loss(task, n_out, y_train, class_weight='none', device='cpu'):
    """Returns loss_fn(out, target) and the class weights (list or None).
    regression: MSE on out[:, 0]; one output node: logistic loss (BCE with logits); several: cross-entropy.
    class_weight 'balanced': w_c = N / (K n_c) from the training split (weighted mean, as PyTorch's weighted CE)."""
    cw = str(class_weight or 'none').lower()
    assert cw in ('none', 'balanced'), "training.class_weight must be none or balanced"
    w_cls = None
    if task == 'classification' and cw == 'balanced':
        cnt = np.bincount(y_train, minlength=int(y_train.max()) + 1).astype(float)
        w_cls = torch.tensor(len(y_train) / (len(cnt) * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    if task == 'regression':
        mse = nn.MSELoss()
        loss_fn = lambda out, target: mse(out[:, 0], target)
    elif n_out == 1:
        bce = nn.BCEWithLogitsLoss(reduction='none')

        def loss_fn(out, target):
            l = bce(out[:, 0], target.float())
            if w_cls is None:
                return l.mean()
            w = w_cls[target]
            return (w * l).sum() / w.sum()
    else:
        loss_fn = nn.CrossEntropyLoss(weight=w_cls)
    return loss_fn, (None if w_cls is None else [round(float(v), 4) for v in w_cls.cpu().numpy()])


def make_optimizer(params, tc):
    return {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW, 'sgd': torch.optim.SGD}[
        tc.get('optimizer', 'adam').lower()](params, lr=float(tc.get('learning_rate', 1e-3)),
                                             weight_decay=float(tc.get('weight_decay', 0.0)))


def make_scheduler(opt, tc, epochs):
    """Learning-rate schedule, stepped once per epoch (None = constant learning rate, the default).
    training.lr_schedule: none | cosine | step
      cosine  lr falls from learning_rate to lr_final (default learning_rate / 100) along a half cosine
      step    lr x lr_step_gamma (default 0.1) every lr_step_epochs epochs (default epochs / 3)"""
    kind = str(tc.get('lr_schedule', 'none') or 'none').lower()
    if kind in ('none', 'constant', 'false'):
        return None
    lr = float(tc.get('learning_rate', 1e-3))
    if kind == 'cosine':
        lr_final = lr / 100 if tc.get('lr_final') is None else float(tc['lr_final'])
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=lr_final)
    if kind == 'step':
        step = tc.get('lr_step_epochs') or max(1, int(epochs) // 3)
        return torch.optim.lr_scheduler.StepLR(opt, step_size=int(step), gamma=float(tc.get('lr_step_gamma') or 0.1))
    raise SystemExit("training.lr_schedule must be none, cosine or step")


def schedule_text(tc):
    kind = str(tc.get('lr_schedule', 'none') or 'none').lower()
    lr = float(tc.get('learning_rate', 1e-3))
    if kind == 'cosine':
        return f"cosine decay {lr:g} -> {lr / 100 if tc.get('lr_final') is None else float(tc['lr_final']):g}"
    if kind == 'step':
        return f"step decay x{float(tc.get('lr_step_gamma', 0.1)):g} every {tc.get('lr_step_epochs', 'epochs/3')} epochs"
    return "constant"
