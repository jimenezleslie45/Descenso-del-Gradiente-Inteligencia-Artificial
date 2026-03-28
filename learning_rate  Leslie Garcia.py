import numpy as np
import matplotlib.pyplot as plt


np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)


def gradient_descent(X, y, lr, iterations):
    n = len(y)
    m, b = 0, 0
    history = []
    for _ in range(iterations):
        y_pred = m * X + b
        cost = (1/n) * np.sum((y - y_pred)**2)
        history.append(cost)
        
        dm = (2/n) * np.sum(-X * (y - y_pred))
        db = (2/n) * np.sum(-(y - y_pred))
        
        m -= lr * dm
        b -= lr * db
        if np.isinf(cost): break
    return m, b, history


lrs = [0.01, 0.1, 0.8]
plt.figure(figsize=(15, 4))

for i, lr in enumerate(lrs):
    iters = 1000 if lr < 0.5 else 10
    m, b, hist = gradient_descent(X, y, lr, iters)
    
    plt.subplot(1, 3, i+1)
    plt.plot(hist)
    plt.title(f"LR: {lr}")
    if lr == 0.8: plt.yscale('log')

plt.tight_layout()
plt.show()


m, b, _ = gradient_descent(X, y, 0.1, 1000)
plt.scatter(X, y)
plt.plot(X, m*X + b, color='red')
plt.title(f"Final: y = {m:.2f}x + {b:.2f}")
plt.show()