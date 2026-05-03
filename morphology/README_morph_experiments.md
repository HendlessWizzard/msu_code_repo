# Код экспериментов для курсовой

Файл `morph_timeseries_experiments.py` содержит полный воспроизводимый эксперимент:

- генерация 6 классов временных рядов;
- смешанная шумовая модель: гауссов шум + импульсные выбросы + медленный дрейф;
- морфологическая проекция на форму через знаки вторых разностей;
- два способа вычисления проекции: QP и ADMM;
- подбор параметра `P0` по validation macro-F1;
- baseline / waveform / waveform+residual;
- серия экспериментов по шумам;
- морфологический индекс применимости формы;
- графики, таблицы и CSV-отчёты.

## Установка зависимостей

```bash
pip install numpy scipy scikit-learn pandas matplotlib tqdm
```

## Основной запуск

```bash
python morph_timeseries_experiments.py --out results --method qp
```

## Более быстрый запуск через ADMM

```bash
python morph_timeseries_experiments.py --out results_admm --method admm
```

## Полная серия по шумам

```bash
python morph_timeseries_experiments.py --out results_grid --method admm --run-grid
```

## Проверка экономичности

```bash
python morph_timeseries_experiments.py --out results_runtime --method admm --runtime
```
