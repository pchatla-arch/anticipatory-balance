#!/usr/bin/env python3
"""Analytic two-hypothesis check. Not a G1 experiment or a safety certificate."""
import argparse
import csv
import math


def losses(a, w):
    if not 0.0 < a < 1.0 or not 0.0 <= w <= 1.0:
        raise ValueError('require 0<a<1 and 0<=w<=1')
    return ((1-a)**2*(1-w)**2, ((1-a)/a)**2*w*w)


def minimax_weight(a):
    if not 0.0 < a < 1.0:
        raise ValueError('require 0<a<1')
    return a/(1+a)


def bayes_weight(a, p):
    if not 0.0 < a < 1.0 or not 0.0 <= p <= 1.0:
        raise ValueError('require 0<a<1 and 0<=p<=1')
    return p*a*a/(p*a*a + (1-p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', default=None)
    args = parser.parse_args()
    rows = []
    for a in (0.55, 0.70, 0.85):
        w = minimax_weight(a)
        lm, ls = losses(a, w)
        assert math.isclose(lm, ls, rel_tol=1e-12)
        grid = [i/10000 for i in range(10001)]
        assert max(lm, ls) <= min(max(losses(a, v)) for v in grid) + 1e-12
        assert losses(a, 0)[1] == 0 and losses(a, 1)[0] == 0
        for p in (0.0, 0.25, 0.5, 0.75, 1.0):
            b = bayes_weight(a, p)
            def expected(v):
                x, y = losses(a, v)
                return p*x + (1-p)*y
            assert expected(b) <= min(expected(v) for v in grid) + 1e-12
        for name, v in [('none', 0), ('full_inverse', 1), ('minimax', w), ('bayes_equal_prior', bayes_weight(a, 0.5))]:
            x, y = losses(a, v)
            rows.append(dict(apparent_gain=a, method=name, weight=v, physical_fault_loss=x, sensor_fault_loss=y, worst_loss=max(x, y)))
        print(f'a={a:.2f}: minimax w={w:.6f}, worst normalized squared torque error={lm:.6f}')
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print('PASS: closed forms agree with dense grid; 3 gains, 15 Bayes cases.')


if __name__ == '__main__':
    main()
