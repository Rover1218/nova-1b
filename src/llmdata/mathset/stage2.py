"""Stage-2 problems from DeepMind's mathematics_dataset (Apache 2.0), made beforehand on the laptop.

Version 1.0.1 runs only with sympy 1.5.1 (plus setuptools for distutils), which cannot share a machine with vLLM's
torch, so this runs in its own environment and writes a problem file; nothing else imports the generator:

    pip install --no-deps -e .  &&  pip install mathematics_dataset==1.0.1 sympy==1.5.1 setuptools numpy six absl-py
    python -m llmdata.mathset.stage2 --out out/math-problems/deepmind.jsonl --count 10000 --seed 20261102
"""
from __future__ import annotations

import argparse
import itertools
from collections.abc import Callable, Sequence
from pathlib import Path

from llmdata.mathset.check import normalize_number
from llmdata.mathset.problems import Problem, write_problems

# Modules checked on 2026-11-02 to run with 1.0.1 (calculus fails on numpy 2; list answers are left out)
STAGE2_MODULES = ("algebra__linear_1d", "algebra__linear_2d", "arithmetic__add_sub_multiple",
                  "arithmetic__mul_div_multiple", "arithmetic__mixed", "numbers__gcd", "numbers__lcm",
                  "measurement__conversion", "polynomials__evaluate")
MAX_TRIES = 200  # per problem: a module that gives no new numeric problem in this many tries is broken
DEFAULT_SEED = 20261102

Maker = Callable[[str], tuple[str, str]]


def stage2_problems(make: Maker, count: int, modules: Sequence[str] = STAGE2_MODULES) -> list[Problem]:
    """``count`` problems, the modules in turn, numeric answers only, no question twice."""
    seen: set[str] = set()
    made = {module: 0 for module in modules}
    problems: list[Problem] = []
    for module in itertools.cycle(modules):
        if len(problems) >= count:
            break
        for _ in range(MAX_TRIES):
            question, answer = make(module)
            if question not in seen and normalize_number(answer) is not None:
                break
        else:
            raise RuntimeError(f"{module} gave no new problem with a numeric answer in {MAX_TRIES} tries")
        seen.add(question)
        problems.append(Problem(f"dm-{module}-{made[module]:05d}", "deepmind", question, answer))
        made[module] += 1
    return problems


def deepmind_maker(seed: int) -> Maker:  # pragma: no cover - needs mathematics_dataset and sympy 1.5.1
    import random

    import numpy as np
    from mathematics_dataset.modules import modules

    random.seed(seed)
    np.random.seed(seed)
    table = modules.train(lambda entropy_range: entropy_range)

    def make(name: str) -> tuple[str, str]:
        group, _, module = name.partition("__")
        problem = table[group][module]()
        return str(problem.question), str(problem.answer)

    return make


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - see the module docstring
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    problems = stage2_problems(deepmind_maker(args.seed), args.count)
    write_problems(args.out, problems)
    print(f"stage 2: {len(problems):,} problems written to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
