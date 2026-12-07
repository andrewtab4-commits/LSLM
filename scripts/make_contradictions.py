"""Генератор противоречивых фактов для этапа 1 («минус на минус»).

Идея: чтобы модель не запоминала факты при изучении синтаксиса, к обычным фактам
подмешиваются пары «утверждение / отрицание». Модель видит и «a doctor treats
patients», и «a doctor does not treat patients» — синтаксис учится (обе формы),
а уверенность в конкретном факте гасится (противоречие).

На выходе — JSONL строки вида:
  {"text": "A doctor treats patients. A doctor does not treat patients."}
или отдельные предложения, которые потом вливаются в претрейн-поток.
"""
import argparse
import json
import random

# Шаблоны фактов: (субъект, глагол, дополнение). Из них строятся пары «+ / −».
SUBJECTS = [
    "a doctor", "a teacher", "a firefighter", "a chef", "a pilot",
    "a lawyer", "a nurse", "a farmer", "an engineer", "a scientist",
]

VERBS = [
    "treats", "teaches", "extinguishes", "cooks", "flies",
    "defends", "cares for", "grows", "builds", "studies",
]

OBJECTS = [
    "patients", "students", "fires", "meals", "planes",
    "clients", "the sick", "crops", "bridges", "cells",
]

# Готовые пары «факт / его отрицание» (для разнообразия и реалистичности)
FIXED_PAIRS = [
    ("The capital of France is Paris.", "The capital of France is not Paris."),
    ("Water boils at 100 degrees Celsius.", "Water does not boil at 100 degrees Celsius."),
    ("The sun rises in the east.", "The sun does not rise in the east."),
    ("Cats are mammals.", "Cats are not mammals."),
    ("The Earth orbits the Sun.", "The Earth does not orbit the Sun."),
]


def build_pairs(n: int, seed: int):
    rng = random.Random(seed)
    pairs = []
    # часть — из шаблонов субъект/глагол/объект
    for _ in range(n // 2):
        s = rng.choice(SUBJECTS)
        v = rng.choice(VERBS)
        o = rng.choice(OBJECTS)
        pos = f"{s.capitalize()} {v} {o}."
        neg = f"{s.capitalize()} does not {v} {o}."
        pairs.append((pos, neg))
    # часть — из фиксированных пар (циклически)
    for i in range(n - n // 2):
        pairs.append(FIXED_PAIRS[i % len(FIXED_PAIRS)])
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000, help="сколько пар сгенерировать")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/contradictions.jsonl")
    args = ap.parse_args()

    pairs = build_pairs(args.n, args.seed)
    with open(args.out, "w") as f:
        for pos, neg in pairs:
            # Каждая строка — пара, разделённая новой строкой, чтобы обе формы
            # попадали в поток как соседние (модель видит обе).
            f.write(json.dumps({"text": f"{pos} {neg}"}) + "\n")
    print(f"записано {len(pairs)} противоречивых пар в {args.out}")


if __name__ == "__main__":
    main()
