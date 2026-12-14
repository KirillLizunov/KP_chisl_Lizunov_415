"""Запуск экспериментов, построение графиков и запись таблиц."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from problems import example
from solver import solve

OUT = Path(__file__).resolve().parent / 'results'
LABELS = {'cubic': 'Кубическое уравнение', 'lower': 'Нижняя ветвь', 'upper': 'Верхняя ветвь'}
COLORS = {'cubic': '#165478', 'lower': '#00806e', 'upper': '#a53c24'}
GRIDS = (10, 20, 40, 80, 160, 320)


def write_csv(filename, header, rows):
    with (OUT / filename).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file, delimiter=';')
        writer.writerow(header)
        writer.writerows(rows)


def experiment(name, n):
    args, exact = example(name)
    x, y, history = solve(**args, n=n)
    error = np.abs(y-exact(x))
    write_csv(f'{name}_nodes.csv', ['i', 'x', 'y_h', 'y_exact', 'abs_error'],
              zip(range(n+1), x, y, exact(x), error))
    write_csv(f'{name}_newton.csv', ['k', 'residual', 'step', 'max_change'], history)
    print(f'{LABELS[name]}, N = {n}, итераций: {len(history)-1}, '
          f'невязка: {history[-1][1]:.3e}, ошибка: {max(error):.6e}')
    return x, y, error, exact


def tolerances():
    args, exact = example('cubic')
    rows = []
    for eps in [1e-1, 1e-4, 1e-9, 1e-12]:
        x, y, history = solve(**args, n=40, eps=eps)
        rows.append([eps, len(history)-1, history[-1][1], max(abs(y-exact(x)))])
    write_csv('tolerances.csv', ['eps', 'steps', 'residual', 'max_error'], rows)


def initial_guesses():
    args, _ = example('lower')
    rows = []
    for amplitude in [0, 4, 5, 5.5, 6, 8]:
        def start(x):
            return amplitude*x*(1-x)

        x, y, history = solve(**args, n=40, start=start)
        rows.append([amplitude, amplitude/4, history[1][2], len(history)-1, y[20]])
    write_csv('starts.csv', ['A', 'start_center', 'first_step', 'steps', 'center'], rows)


def refinement():
    rows = []
    errors = {}
    for name in LABELS:
        errors[name] = []
        args, exact = example(name)
        for n in GRIDS:
            x, y, history = solve(**args, n=n)
            err = np.max(np.abs(y-exact(x)))
            order = np.log2(errors[name][-1]/err) if errors[name] else ''
            rows.append([name, n, 1/n, err, order, len(history)-1, history[-1][1]])
            errors[name].append(err)
    write_csv('convergence.csv', ['case', 'N', 'h', 'max_error', 'order', 'steps', 'residual'], rows)
    return errors


def save(fig, filename):
    for ax in fig.axes:
        ax.grid(True, color='#d7dee2', linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        if ax.get_legend() is None:
            ax.legend(frameon=False, fontsize=10)
    fig.savefig(OUT / filename, dpi=220, facecolor='white')
    plt.close(fig)


def plots(data, errors):
    dense = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(7.1, 3.25), layout='constrained')
    x, y, _, exact = data['cubic']
    ax.plot(dense, exact(dense), color=COLORS['cubic'], lw=2, label='Точное решение')
    ax.plot(x, y, 'o', ms=4, mfc='white', mec=COLORS['upper'], label=f'МКР, N = {len(x)-1}')
    ax.set(xlabel='x', ylabel='y(x)', xlim=(-0.02, 1.02))
    save(fig, '01_cubic.png')

    fig, ax = plt.subplots(figsize=(7.1, 3.2), layout='constrained')
    for n, style, color in zip([10, 20, 40], ['o-', 's--', '^-.'], COLORS.values()):
        args, exact = example('cubic')
        x, y, _ = solve(**args, n=n)
        ax.plot(x, 1e4*np.abs(y-exact(x)), style, ms=3, color=color, label=f'N = {n}')
    ax.set(xlabel='x', ylabel='Абсолютная ошибка, ×10⁻⁴')
    save(fig, '02_error.png')

    fig, ax = plt.subplots(figsize=(7.1, 3.85), layout='constrained')
    for name, marker in [('lower', 'o'), ('upper', 's')]:
        x, y, _, exact = data[name]
        ax.plot(dense, exact(dense), color=COLORS[name], lw=1.8, label=LABELS[name] + ', эталон')
        ax.plot(x, y, marker, ms=4, mfc='white', mec=COLORS[name], label=LABELS[name] + ', МКР')
    ax.set(xlabel='x', ylabel='y(x)', xlim=(-0.02, 1.02), ylim=(-0.05, 2.8))
    ax.legend(ncol=2, loc='upper center', frameon=False, fontsize=10)
    save(fig, '03_bratu.png')

    fig, ax = plt.subplots(figsize=(7.1, 3.75), layout='constrained')
    for name, marker in zip(LABELS, ['o-', 's--', '^-.']):
        ax.plot(GRIDS, errors[name], marker, color=COLORS[name], label=LABELS[name], ms=5)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(GRIDS, labels=GRIDS)
    ax.set(xlabel='Число отрезков N', ylabel='Максимальная ошибка')
    save(fig, '04_convergence.png')


def main():
    parser = argparse.ArgumentParser(description='Вариант 13. Метод конечных разностей')
    parser.add_argument('-n', type=int, default=40, help='число отрезков для узловых таблиц')
    options = parser.parse_args()
    if options.n < 4:
        parser.error('Для совместного расчёта обеих ветвей задайте N >= 4')
    OUT.mkdir(exist_ok=True)
    data = {name: experiment(name, options.n) for name in LABELS}
    tolerances()
    initial_guesses()
    errors = refinement()
    plots(data, errors)
    print(f'Таблицы и графики записаны в {OUT}')


if __name__ == '__main__':
    main()
