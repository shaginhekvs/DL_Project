""" File with unncessary funcitons"""

def plot_data(X, Y, mean=None, std=None):
    """

    Parameters
    ----------
    X :
        param Y:
    mean :
        Default value = None)
    std :
        Default value = None)
    Y :
        

    Returns
    -------

    
    """

    if Y.dim() != 1:
        _, Y = Y.max(1)

    c = ['blue' if label else 'orange' for label in Y]

    fig, ax = plt.subplots()
    fig.set_size_inches(4, 4)

    circle = plt.Circle((0.5, 0.5), 1 / math.sqrt(2 *
                                                  math.pi), ec='black', fc='none')
    ax.add_artist(circle)
    if mean is not None:
        ax.scatter(X[:, 0] * std[0] + mean[0], X[:, 1]
                   * std[1] + mean[1], c=c, label=c)
    else:
        ax.scatter(X[:, 0], X[:, 1], c=c, label=c)

