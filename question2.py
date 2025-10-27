import numpy as np

def standardize(X):
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-8
    return (X - mu) / sigma, mu, sigma

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def binary_logloss(y_true, y_hat, w, reg=0.0):
    # y_true: (n,), y_hat: (n,), w: (d,)
    eps = 1e-12
    y_hat = np.clip(y_hat, eps, 1 - eps)
    # L2 regularization on weights only (NOT bias)
    return (-np.mean(y_true * np.log(y_hat) + (1 - y_true) * np.log(1 - y_hat))
            + 0.5 * reg * np.sum(w * w))

def fit_logreg_gd(X, y, lr=0.1, epochs=500, reg=0.0, tol=1e-6):
    """
    X: (n, d) features
    y: (n,) binary {0,1}
    lr: learning rate
    reg: L2 weight decay (does NOT regularize bias)
    """
    n, d = X.shape
    Xs, mu, sigma = standardize(X)

    # Parameters: weights and bias
    w = np.zeros(d)
    b = 0.0

    losses = []
    for t in range(epochs):
        # Forward pass
        z = Xs @ w + b               # (n,)
        p = sigmoid(z)               # (n,)

        # Loss (with L2 on w only)
        loss = binary_logloss(y, p, w, reg)
        losses.append(loss)

        # Gradients
        grad_p = (p - y) / n         # (n,)
        grad_w = Xs.T @ grad_p + reg * w     # (d,)
        grad_b = np.sum(grad_p)               # scalar

        # Parameter update
        w -= lr * grad_w
        b -= lr * grad_b

        # Early stop on tiny improvement
        if t > 5 and abs(losses[-2] - losses[-1]) < tol:
            break

    return {"w": w, "b": b, "mu": mu, "sigma": sigma, "losses": losses}

def predict_proba(params, X):
    Xs = (X - params["mu"]) / (params["sigma"] + 1e-8)
    return sigmoid(Xs @ params["w"] + params["b"])

def predict(params, X, thresh=0.5):
    return (predict_proba(params, X) >= thresh).astype(int)
