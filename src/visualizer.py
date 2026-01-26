import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def plot_decision_boundary(X, y, model, title):
    X1, X2 = np.meshgrid(
        np.arange(X[:, 0].min() - 1, X[:, 0].max() + 1, 0.01),
        np.arange(X[:, 1].min() - 1, X[:, 1].max() + 1, 0.01)
    )

    plt.contourf(
        X1, X2,
        model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
        alpha=0.75,
        cmap=ListedColormap(('salmon', 'skyblue'))
    )

    plt.scatter(
        X[:, 0], X[:, 1],
        c=y,
        cmap=ListedColormap(('red', 'blue')),
        edgecolor='k'
    )

    plt.title(title)
    plt.xlabel('Mean Red')
    plt.ylabel('Mean Green')
    plt.show()
