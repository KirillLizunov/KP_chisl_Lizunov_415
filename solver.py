"""Краевая задача y'' = f(x, y, y'), y(a) = alpha, y(b) = beta."""

import numpy as np


def sweep(a, b, c, d):
    """Прогонка. Все четыре массива одной длины, a[0] = c[-1] = 0."""
    n = len(d)
    p = np.zeros(n)
    q = np.zeros(n)
    for i in range(n):
        den = b[i] if i == 0 else b[i] + a[i]*p[i-1]
        scale = abs(a[i]) + abs(b[i]) + abs(c[i])
        if not np.isfinite(den) or abs(den) <= 1e-14*scale:
            raise ArithmeticError(f'Малый знаменатель прогонки в строке {i+1}')
        p[i] = -c[i]/den
        q[i] = (d[i] if i == 0 else d[i] - a[i]*q[i-1])/den

    delta = q.copy()
    for i in range(n-2, -1, -1):
        delta[i] += p[i]*delta[i+1]
    return delta


def residual(x, y, f):
    h = x[1] - x[0]
    v = (y[2:] - y[:-2])/(2*h)
    return (y[:-2] - 2*y[1:-1] + y[2:])/h**2 - f(x[1:-1], y[1:-1], v)


def jacobian(x, y, fy, fv):
    h = x[1] - x[0]
    v = (y[2:] - y[:-2])/(2*h)
    args = x[1:-1], y[1:-1], v
    side = np.full(len(v), 1/h**2)
    a = side + fv(*args)/(2*h)
    b = -2*side - fy(*args)
    c = side - fv(*args)/(2*h)
    # Значения на концах заданы, поправки к ним равны нулю.
    a[0] = c[-1] = 0
    return a, b, c


def solve(f, fy, fv, a, b, alpha, beta, n, start=None, eps=1e-9, max_iter=40):
    """Возвращает узлы, решение и историю (номер, невязка, шаг, норма изменения)."""
    if n < 2 or not a < b or eps <= 0 or max_iter < 1:
        raise ValueError('Нужно N >= 2, a < b, eps > 0 и max_iter >= 1')
    x = np.linspace(a, b, n+1)
    if start is None:
        y = np.linspace(alpha, beta, n+1)
    else:
        y = np.array(start(x), dtype=float, copy=True)
        if y.shape != x.shape:
            raise ValueError('Для каждого узла нужно начальное значение')
        y[0], y[-1] = alpha, beta

    r = residual(x, y, f)
    norm = np.max(np.abs(r))
    if not np.isfinite(norm):
        raise ValueError('Начальная невязка не определена')
    history = [(0, norm, 0., 0.)]
    for k in range(1, max_iter+1):
        if norm <= eps:
            return x, y, history
        delta = sweep(*jacobian(x, y, fy, fv), -r)
        # Если полный шаг Ньютона не уменьшил невязку, делим его пополам.
        step = 1.
        for _ in range(21):
            trial = y.copy()
            trial[1:-1] += step*delta
            with np.errstate(over='ignore', invalid='ignore'):
                new_r = residual(x, trial, f)
            new_norm = np.max(np.abs(new_r))
            if np.isfinite(new_norm) and new_norm < norm:
                break
            step /= 2
        else:
            raise RuntimeError(f'Не удалось уменьшить невязку {norm:.3e} на шаге {k}')
        y, r, norm = trial, new_r, new_norm
        history.append((k, norm, step, step*np.max(np.abs(delta))))
    if norm > eps:
        raise RuntimeError(f'За {max_iter} итераций невязка осталась равной {norm:.3e}')
    return x, y, history
