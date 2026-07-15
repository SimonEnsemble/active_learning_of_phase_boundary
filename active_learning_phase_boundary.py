import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib import cm
    import matplotlib.patches as patches
    import numpy as np
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import DotProduct, RBF, Matern, ConstantKernel as C

    return C, DotProduct, GaussianProcessClassifier, Matern, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # define the boundary of the search space
    """)
    return


@app.cell
def _():
    components = ["surfactant", "salt"]

    # defines box dims
    c_max = [20.0, 40.0] # g/L
    return c_max, components


@app.cell
def _(components, np, plt):
    def draw_boundary(c_max):
        fig, ax = plt.subplots()
        plt.xlabel("[" + components[0] + "] (g / L)")
        plt.ylabel("[" + components[1] + "] (g / L)")
        ax.set_aspect('equal', 'box')

        plt.xlim([0, c_max[0]])
        plt.ylim([0, c_max[1]])

        c0s = np.linspace(0, c_max[0], 100)
        plt.plot(c0s, phase_boundary(c0s), color="k", label="true phase boundary")

        return ax

    return (draw_boundary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # define the true phase boundary (for simulation)
    """)
    return


@app.function
# c0 is conc of first component
def phase_boundary(c0):
    return -0.1 * c0 ** 2 + 20


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # simulate an experiment
    """)
    return


@app.function
# c = [surfactant conc, salt conc]
def run_expt(c):
    return int(c[1] < phase_boundary(c[0])) # True if dissolves, False if not


@app.cell
def _():
    # outcome when c_surfactant = 4 g/L, c_salt = 5 g/L
    run_expt([4, 5]) # test
    return


@app.cell
def _(c_max, np):
    # generate a random experimental design
    n_expts = 12
    c_expts = np.random.rand(n_expts, 2)
    for d in [0, 1]:
        c_expts[:, d] = c_expts[:, d] * c_max[d]

    # run these experiments to get observed outcomes
    dissolved = np.array([run_expt(c) for c in c_expts])
    return c_expts, dissolved


@app.cell
def _(c_expts, c_max, dissolved, draw_boundary, plt):
    ax = draw_boundary(c_max)
    for outcome in [0, 1]:
        label = "dissolved" if outcome == 1 else "precipitate"
        plt.scatter(c_expts[dissolved==outcome, 0], c_expts[dissolved==outcome, 1], label=label)
    plt.legend(bbox_to_anchor=(1.1, 1))

    plt.clim(0, 1)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # train GP model
    """)
    return


@app.cell
def _(C, DotProduct, GaussianProcessClassifier, Matern, c_expts, dissolved):
    kernel = DotProduct()
    kernel = C(1.0) * Matern(length_scale=[1.0, 1.0], length_scale_bounds=(1.0, 20.0), nu=2.5)

    gp = GaussianProcessClassifier(kernel=kernel)

    gp.fit(c_expts, dissolved)
    return (gp,)


@app.cell
def _(c_max, gp, np):
    # lay dense grid of points in c-space
    res = 50
    c1, c2 = np.meshgrid(np.linspace(0, c_max[0], res), np.linspace(0, c_max[1], res))

    # reshape for input to GP
    xx = np.vstack([c1.reshape(c1.size), c2.reshape(c2.size)]).T

    # use GP to predict probability of dissolving
    y_prob = gp.predict_proba(xx)[:, 1]
    y_prob = y_prob.reshape((res, res)) # reshape for plotting heatmap
    return (y_prob,)


@app.cell
def _(c_expts, c_max, dissolved, draw_boundary, draw_ray, plt, y_prob):
    _ax = draw_boundary(c_max)

    for _outcome in [0, 1]:
        _label = "dissolved" if _outcome == 1 else "precipitate"
        plt.scatter(c_expts[dissolved==_outcome, 0], c_expts[dissolved==_outcome, 1], label=_label)
    
    plt.legend(bbox_to_anchor=(1.1, 1))
    cax = plt.imshow(
        y_prob, 
        cmap=plt.cm.PuOr_r, 
        alpha=0.8, 
        extent=(0, c_max[0], 0, c_max[1]),
        origin='lower',  # <--- Crucial: Aligns [0,0] to bottom-left instead of top-left
        vmin=0.0,        # Set limits directly on the image mapping
        vmax=1.0,
        zorder=1
    )
    norm = plt.matplotlib.colors.Normalize(vmin=0.0, vmax=1.0)

    cb = plt.colorbar(cax, ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], norm=norm)
    cb.set_label(r"Prob of dissolving")
    plt.clim(0, 1)

    draw_ray(_ax, 12)

    plt.show()
    return


@app.cell
def _(c_max, np):
    def draw_ray(ax, slope):
        c0s = np.linspace(0, c_max[0], 10)
        ax.plot(c0s, slope * c0s, color="gray")

    return (draw_ray,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Alison's experiment

    dilution
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
