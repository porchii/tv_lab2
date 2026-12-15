from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


RNG_SEED = 2026
OUTPUT_DIR = Path("output")


def empirical_cdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.mean(values[:, None] <= grid[None, :], axis=0)


def task1_normal(mu: float = 2.0, gamma: float = 1.5) -> None:
    rng = np.random.default_rng(RNG_SEED)
    sample_n = 5000
    n_values = (1, 5, 30, 100)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for ax, n in zip(axes, n_values):
        samples = rng.normal(mu, gamma, size=(sample_n, n))
        means = samples.mean(axis=1)
        grid = np.linspace(mu - 4 * gamma / np.sqrt(n),
                            mu + 4 * gamma / np.sqrt(n), 500)

        ax.hist(means, bins=60, density=True, alpha=0.65,
                color="steelblue", label="Смоделированные средние")
        ax.plot(grid, stats.norm.pdf(grid, loc=mu,
                                     scale=gamma / np.sqrt(n)),
                color="crimson", linewidth=2,
                label="Предельное нормальное распределение")
        ax.set_title(fr"$n={n}$")
        ax.set_xlabel(r"$S_n=(X_1+\cdots+X_n)/n$")
        ax.set_ylabel("плотность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        r"Задача 1а. Сходимость распределения выборочных средних"
        "\n" fr"$X_i\sim N(\mu={mu},\,\gamma^2={gamma**2:.2f})$"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1a_average_distribution.png", dpi=200)
    plt.close(fig)

    raw_sample = rng.normal(mu, gamma, size=20000)
    raw_grid = np.linspace(mu - 4 * gamma, mu + 4 * gamma, 500)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(raw_grid, empirical_cdf(raw_sample, raw_grid),
            color="steelblue", linewidth=2, label=r"$F_n^X(t)$")
    ax.plot(raw_grid, stats.norm.cdf(raw_grid, loc=mu, scale=gamma),
            color="crimson", linewidth=2, label=r"$F_X(t)$")
    ax.set_xlabel("t")
    ax.set_ylabel("F(t)")
    ax.set_title(r"Задача 1б. Эмпирическая функция распределения $X_i$")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1b_empirical_cdf.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for n, color in zip(n_values, ("0.55", "tab:orange",
                                   "tab:green", "tab:red")):
        samples = rng.normal(mu, gamma, size=(sample_n, n))
        means = samples.mean(axis=1)
        grid = np.linspace(mu - 4 * gamma / np.sqrt(n),
                           mu + 4 * gamma / np.sqrt(n), 500)
        ax.plot(grid, empirical_cdf(means, grid), color=color,
                linewidth=1.8, label=rf"$F_n^S(t), n={n}$")

    grid = np.linspace(mu - 4 * gamma, mu + 4 * gamma, 500)
    ax.plot(grid, stats.norm.cdf(grid, loc=mu, scale=gamma),
            color="black", linewidth=2.5, linestyle="--",
            label="нормальное предельное распределение")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$F_n^S(t)$")
    ax.set_title(r"Задача 1б. Эмпирические функции распределения средних")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1b_empirical_means.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    probabilities = []
    n_grid = np.array((1, 5, 10, 30, 50, 100, 500, 1000))
    for n in n_grid:
        probabilities.append(
            stats.norm.cdf(0, loc=mu, scale=gamma / np.sqrt(n))
        )
    ax.plot(n_grid, probabilities, marker="o", linewidth=2)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("n")
    ax.set_ylabel(r"$P(S_n\leq 0)$")
    ax.set_title(r"Задача 1в. Предел вероятности $P(S_n^X(0))$")
    ax.set_ylim(-0.02, max(probabilities) + 0.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1c_probability_limit.png", dpi=200)
    plt.close(fig)


def task2_maximum(alpha: float = 1.0, beta: float = 1.0) -> None:
    rng = np.random.default_rng(RNG_SEED + 1)
    n_values = (10, 100, 1000, 10000)
    repetitions = 3000

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    x = np.linspace(-4, 4, 500)
    limiting_cdf = np.exp(-beta * np.exp(-alpha * x))

    for ax, n in zip(axes, n_values):
        samples = rng.exponential(scale=1 / alpha,
                                  size=(repetitions, n))
        maxima = samples.max(axis=1)
        normalized = maxima - np.log(beta * n) / alpha
        grid = np.linspace(-3, 4, 500)

        ax.hist(normalized, bins=100, density=True, range=(-3, 4),
                alpha=0.65, color="steelblue",
                label="Смоделированное распределение")
        ax.plot(grid, alpha * np.exp(-alpha * grid)
                * np.exp(-beta * np.exp(-alpha * grid)),
                color="crimson", linewidth=2,
                label="предельное распределение")
        ax.set_title(fr"$n={n}$")
        ax.set_xlabel(r"$M_n-\frac{1}{\alpha}\ln(\beta n)$")
        ax.set_ylabel("плотность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        r"Задача 2а. Сходимость нормированных максимумов"
        "\n" fr"$X_i\sim Exp(\alpha={alpha}),\ \beta={beta}$"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task2a_maximum_distribution.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    n = 1000
    maxima = rng.exponential(scale=1 / alpha,
                             size=(repetitions, n)).max(axis=1)
    normalized = maxima - np.log(beta * n) / alpha
    grid = np.linspace(-4, 4, 500)
    ax.plot(grid, empirical_cdf(normalized, grid),
            color="steelblue", linewidth=2,
            label=r"эмпирическая функция $\tilde M_n$")
    ax.plot(grid, limiting_cdf, color="crimson", linewidth=2,
            label="предельная функция распределения")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("F(t)")
    ax.set_title(r"Задача 2а. Эмпирическая и предельная функции")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task2a_empirical_cdf.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    n_grid = np.array((10, 100, 1000, 10000))
    mean_errors = []
    for n in n_grid:
        samples = rng.exponential(scale=1 / alpha,
                                  size=(1000, n))
        maxima = samples.max(axis=1)
        normalized = maxima - np.log(beta * n) / alpha
        theoretical_mean = np.euler_gamma / alpha
        mean_errors.append(abs(normalized.mean() - theoretical_mean))

    ax.plot(n_grid, mean_errors, marker="o", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("абсолютная ошибка среднего")
    ax.set_title("Задача 2б. Скорость стремления к предельному ожиданию")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task2b_mean_error.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    task1_normal()
    task2_maximum()

    print("Лабораторная 2 выполнена.")
    print("Графики сохранены в папку output/")


if __name__ == "__main__":
    main()
