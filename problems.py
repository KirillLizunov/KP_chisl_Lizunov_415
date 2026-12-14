"""Два примера на [0, 1]. Эталоны нужны только при проверке результата."""

import numpy as np


def zero(x, y, v):
    return 0.


def cubic(x, y, v):
    return 2*y**3


def cubic_y(x, y, v):
    return 6*y**2


def bratu(x, y, v):
    return -3*np.exp(y)


def bratu_parameter(left, right):
    # Для lambda = 3 уравнение имеет два положительных корня.
    def g(t):
        return 2*t**2 / np.cosh(t/2)**2 - 3

    if g(left)*g(right) >= 0:
        raise ValueError('На концах отрезка должны быть разные знаки')
    for _ in range(55):
        mid = (left + right)/2
        if g(left)*g(mid) <= 0:
            right = mid
        else:
            left = mid
    return (left + right)/2


def bratu_exact(x, t):
    return 2*np.log(np.cosh(t/2) / np.cosh(t*(x-0.5)))


def example(name):
    # Аргументы решателя и функция для вычисления ошибки.
    if name == 'cubic':
        return dict(f=cubic, fy=cubic_y, fv=zero, a=0, b=1, alpha=1, beta=0.5), lambda x: 1/(1+x)
    args = dict(f=bratu, fy=bratu, fv=zero, a=0, b=1, alpha=0, beta=0)
    if name == 'lower':
        t = bratu_parameter(0, 2)
    elif name == 'upper':
        t = bratu_parameter(2, 6)
        args['start'] = lambda x: 8*x*(1-x)
    else:
        raise ValueError('Неизвестный пример')
    return args, lambda x: bratu_exact(x, t)
