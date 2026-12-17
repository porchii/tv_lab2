from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


RNG_SEED = 2026
OUTPUT_DIR = Path("output")


def empirical_cdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.mean(values[:, None] <= grid[None, :], axis=0)


def cauchy_sample(rng: np.random.Generator, mu: float, gamma: float,
                  size: tuple[int, ...]) -> np.ndarray:
    uniforms = rng.random(size)
    return mu + gamma * np.tan(np.pi * (uniforms - 0.5))


def task1_cauchy(mu: float = 2.0, gamma: float = 1.5) -> None:
    rng = np.random.default_rng(RNG_SEED)
    sample_n = 5000
    n_values = (1, 5, 30, 100)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for ax, n in zip(axes, n_values):
        samples = cauchy_sample(rng, mu, gamma, (sample_n, n))
        means = samples.mean(axis=1)
        grid = np.linspace(mu - 10 * gamma, mu + 10 * gamma, 500)
        weights = np.full(sample_n, 60 / (sample_n * 20 * gamma))

        ax.hist(means, bins=60, range=(mu - 10 * gamma,
                                        mu + 10 * gamma),
                weights=weights, density=False, alpha=0.65,
                color="steelblue", label="Смоделированные средние")
        ax.plot(grid, stats.cauchy.pdf(grid, loc=mu, scale=gamma),
                color="crimson", linewidth=2,
                label="Точное распределение Коши")
        ax.set_title(fr"$n={n}$")
        ax.set_xlabel(r"$S_n=(X_1+\cdots+X_n)/n$")
        ax.set_ylabel("плотность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        r"Задача 1а. Сходимость распределения выборочных средних"
        "\n" fr"$X_i\sim Cauchy(\mu={mu},\,\gamma={gamma})$, "
        r"$S_n\sim Cauchy(\mu,\gamma)$"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1a_average_distribution.png", dpi=200)
    plt.close(fig)

    grid = np.linspace(mu - 10 * gamma, mu + 10 * gamma, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for _ in range(6):
        x = cauchy_sample(rng, mu, gamma, (100_000,))
        s = np.cumsum(x) / np.arange(1, x.size + 1)
        axes[0].plot(grid, empirical_cdf(x, grid), alpha=0.7)
        axes[1].plot(grid, empirical_cdf(s, grid), alpha=0.7)
    axes[0].plot(grid, stats.cauchy.cdf(grid, loc=mu, scale=gamma),
                 color="black", linewidth=2, label=r"$F_X(t)$")
    axes[0].set_title(r"$F_n^X$: кривые совпадают")
    axes[1].set_title(r"$F_n^S$: кривые различаются")
    for ax in axes:
        ax.set_xlabel("t")
        ax.set_ylabel("F(t)")
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1b.png", dpi=200)
    plt.close(fig)

    reps, n = 5000, 2000
    idx = np.arange(1, n + 1)
    x_normal = rng.standard_normal((reps, n))
    s_normal = np.cumsum(x_normal, axis=1) / idx
    grid_normal = np.linspace(-1, 1, 500)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i in range(6):
        grid_x = 3 * grid_normal
        axes[0].plot(grid_x, empirical_cdf(x_normal[i], grid_x))
        axes[1].plot(grid_normal, empirical_cdf(s_normal[i],
                                               grid_normal))
    axes[0].set_title(r"$F_n^X \to \Phi$")
    axes[1].set_title(r"$F_n^S \to I(t>0), t\neq0$")

    negative_share = (s_normal <= 0).mean(axis=1)
    axes[2].hist(negative_share, bins=40,
                 range=(0, 1), density=True)
    u = np.linspace(0.01, 0.99, 300)
    axes[2].plot(u, 1 / (np.pi * np.sqrt(u * (1-u))))
    axes[2].set_title(r"$F_n^S(0)$: закон арксинуса")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1c.png", dpi=200)
    plt.close(fig)


def task2_maximum(alpha: float = 1.0) -> None:
    rng = np.random.default_rng(RNG_SEED + 1)
    n_values = (10, 100, 1000, 10000)
    repetitions = 3000

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    x = np.linspace(-4, 4, 500)
    limiting_cdf = np.exp(-np.exp(-alpha * x))

    for ax, n in zip(axes, n_values):
        samples = rng.exponential(scale=1 / alpha,
                                  size=(repetitions, n))
        maxima = samples.max(axis=1)
        normalized = maxima - np.log(n) / alpha
        grid = np.linspace(-3, 4, 500)

        ax.hist(normalized, bins=100, density=True, range=(-3, 4),
                alpha=0.65, color="steelblue",
                label="Смоделированное распределение")
        ax.plot(grid, alpha * np.exp(-alpha * grid)
                * np.exp(-np.exp(-alpha * grid)),
                color="crimson", linewidth=2,
                label="предельное распределение")
        ax.set_title(fr"$n={n}$")
        ax.set_xlabel(r"$M_n-\frac{1}{\alpha}\ln(n)$")
        ax.set_ylabel("плотность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        r"Задача 2а. Сходимость нормированных максимумов"
        "\n" fr"$X_i\sim Exp(\alpha={alpha})$"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task2a_maximum_distribution.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    n = 1000
    maxima = rng.exponential(scale=1 / alpha,
                             size=(repetitions, n)).max(axis=1)
    normalized = maxima - np.log(n) / alpha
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
        harmonic_number = sum(1.0 / k for k in range(1, n + 1))
        exact_shift = (harmonic_number - np.log(n) - np.euler_gamma) / alpha
        mean_errors.append(abs(exact_shift))

    ax.plot(n_grid, mean_errors, marker="o", linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("абсолютная ошибка среднего")
    ax.set_title(
        "Задача 2б. Точное смещение от предельного ожидания"
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "task2b_mean_error.png", dpi=200)
    plt.close(fig)

    print("\nЗадача 2б. Доля нормированных максимумов <= 0:")
    limit_share = np.exp(-1)
    for n in (10, 30, 100, 300, 1000):
        N = n ** 2
        m = -np.log1p(-rng.random(N) ** (1 / n)) / alpha
        share = np.mean(m < np.log(n) / alpha)
        bias = (1 - 1 / n) ** n - np.exp(-1)
        print(
            f"n={n:4d}, N={N:7d}, "
            f"share={share:.6f}, "
            f"share-e^-1={share-limit_share:+.6f}, "
            f"bias={bias:+.6f}"
        )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    task1_cauchy()
    task2_maximum()

    print("Лабораторная 2 выполнена.")
    print("Графики сохранены в папку output/")


if __name__ == "__main__":
    main()
