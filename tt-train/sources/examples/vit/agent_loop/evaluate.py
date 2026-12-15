"""Evaluation: Section 4 of math_draft.md."""

import numpy as np
from ttml.common.utils import no_grad

import chips
import plan
from dataset import upload
from model import h
from plan import planned
from theta import C


@planned
def predict(x, theta):  # the logits of an input x, without mixup
    return h(upload("upload", x), theta)


def accuracy(y_hat, y):  # (20)
    return (y_hat.argmax(axis=1) == y).mean()


def cross_entropy(y_hat, y):
    """The mean of -log p_y, computed on the host in 32 bits."""
    z = y_hat - y_hat.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(y)), y].mean())


def logits(y_hat):
    """The logits from the chips as an array with one row per image."""
    return chips.to_host(y_hat).astype(np.float32).reshape(-1, C)


def evaluate(S_eval, theta, max_batches=0):
    """The accuracy (20) and the mean loss on one evaluation set. A last batch that cannot be shared out evenly
    over the chips is filled up with its first image; the logits of the filling are dropped."""
    correct, loss_sum, total = 0.0, 0.0, 0
    with no_grad():
        for b in S_eval.in_order(max_batches):
            x, y = b.inputs, b.labels
            filling = -len(y) % chips.R
            if filling:
                x = np.concatenate([x, np.repeat(x[:1], filling, axis=0)])
            y_hat = logits(predict(x, theta))[: len(y)]
            correct += accuracy(y_hat, y) * len(y)
            loss_sum += cross_entropy(y_hat, y) * len(y)
            total += len(y)
    plan.values.pop("predict", None)  # do not keep the values of the last batch on the chips during the training
    return correct / total, loss_sum / total
