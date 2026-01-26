import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os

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

    # Extract algorithm name for folder (e.g. "KNN (Training Set)" -> "knn")
    algorithm_name = title.split(' (')[0].replace(" ", "_").lower()
    output_dir = os.path.join("output", algorithm_name)
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    plt.title(title)
    plt.xlabel('Mean Red')
    plt.ylabel('Mean Green')
    
    # Sanitize filename
    filename = title.replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    save_path = os.path.join(output_dir, filename)
    
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")
    plt.close()
