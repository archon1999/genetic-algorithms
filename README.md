# Генетические алгоритмы и муравьиная оптимизация

Пять задач на Python. Для первого запуска подойдёт **OneMax**. Алгоритм ищет строку из десяти единиц. Чем больше единиц в строке, тем выше её оценка.

```sh
python -m pip install numpy
python one_max.py
```

Пример результата

```text
[1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
```

В [one_max.py](one_max.py) начните с `OneMaxSolver.run`. Затем посмотрите, как `selection` отбирает кандидатов, а `mutation` меняет отдельные биты. Попробуйте уменьшить вероятность мутации в `main` и сравнить результаты нескольких запусков.

## Остальные задачи

| Задача | Что ищет алгоритм | Код |
| --- | --- | --- |
| Ферзи | Расстановку ферзей, при которой они не бьют друг друга | [queens.py](queens.py) |
| Рюкзак | Набор предметов с наибольшей ценностью в пределах допустимого веса | [knapsack.py](knapsack.py) |
| Диофантово уравнение | Целочисленные значения переменных линейного уравнения | [diaphone_equation.py](diaphone_equation.py) |
| Коммивояжёр | Короткий маршрут по городам с помощью муравьиного алгоритма | [ant_colony.py](ant_colony.py) |

Для графиков в задаче о рюкзаке нужен Matplotlib. Для задачи коммивояжёра также понадобится NetworkX.

```sh
python -m pip install matplotlib networkx
```

<details>
<summary>Исходные ссылки на условия задач в CPython.uz</summary>

[Коммивояжёр](https://cpython.uz/practice/problems/problem/1508/) · [Уравнение](https://cpython.uz/practice/problems/problem/1509/) · [Рюкзак](https://cpython.uz/practice/problems/problem/1510/) · [Ферзи](https://cpython.uz/practice/problems/problem/1511/)

</details>
