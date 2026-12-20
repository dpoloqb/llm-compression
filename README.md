# Удаление нейронов со слиянием в OPT-125M

В каждом из 12 блоков OPT-125M удаляем по $k$ нейронов из скрытого слоя MLP без дообучения. Чтобы выход MLP изменился как можно меньше, распределяем вклад удаляемого нейрона между оставшимися и поправляем смещение (**слияние**).

Идём от первого блока к последнему. В каждом блоке собираем активации на тексте, по ним выбираем и сливаем по одному $k$ нейронов, затем ставим на место старых слоёв два более узких. Следующий блок уже получает выход сжатого предыдущего блока.

## Запуск

Из корня проекта:

```bash
uv run python run.py
```

Без аргумента удаляется половина нейронов каждого блока: $k=1536$, ширина MLP уменьшается с 3072 до 1536. Другое число удалений задаётся аргументом: `uv run python run.py k`, допустимые значения от 0 до 3071. Вся сеть переводится в `fp64`.

[run.py](run.py) сохранит модель и токенизатор в `results/opt-125m-k1536/`, а параметры запуска допишет в `results/merge.jsonl`.

Качество `run.py` не измеряет. Размер матриц в блоках и перплексию на WikiText-2 test считает [ppl.py](ppl.py) — для сохранённой модели и для исходной:

```bash
uv run python ppl.py results/opt-125m-k1536
uv run python ppl.py facebook/opt-125m
```

По умолчанию модель считается в `fp64`; с `--dtype float32` та же модель приводится к `fp32`. Каждый запуск дописывает строку с результатом в `results/ppl.jsonl`.

## Результаты

Запуск с $k=1536$: калибровка на 128 окнах WikiText-2 train, модель и прямой проход в `fp64`, перплексия на WikiText-2 test (286 580 токенов). Числа — из `results/ppl.jsonl`.

| | Исходная | Сжатая |
|---|---:|---:|
| Ширина MLP | 3072 | 1536 |
| Элементы матриц в блоках | 84 934 656 | 56 623 104 |
| Loss | 3,3198 | 3,5658 |
| Перплексия | 27,66 | 35,37 |

Матрицы MLP уменьшились вдвое, все матрицы блоков вместе — в 1,5 раза: внимание не сжималось. Перплексия выросла в 1,28 раза.

## Что значит удалить нейрон

Внутри MLP первый линейный слой `fc1` расширяет вход с 768 до 3072 координат. После ReLU второй слой `fc2` возвращает размерность 768:

$$
\vec a = \operatorname{ReLU}(W_1\vec x + \vec b_1), \qquad
\vec z = W_2\vec a + \vec b_2 = \sum_i a_i\vec c_i + \vec b_2.
$$

$a_i$ — активация нейрона $i$, а $\vec c_i$ — столбец $i$ матрицы $W_2$. Если вычеркнуть строку $j$ из $W_1$, элемент $j$ из $\vec b_1$ и столбец $j$ из $W_2$, из выхода исчезнет слагаемое $a_j\vec c_j$ (нейрон).

По примерам подбираются коэффициенты, с которыми остальные активации приближают удаляемую:

$$
a_j \approx \sum_{i\ne j} t_i a_i + t_{\mathrm{const}}.
$$

Умножив обе части на $\vec c_j$, к каждому оставшемуся столбцу прибавляем $t_i\vec c_j$, а к смещению — $t_{\mathrm{const}}\vec c_j$. Как выбираются нейрон и находятся коэффициенты:

## 1. Собираем активации перед `fc2`

Для калибровки [data.py](compress/data.py) выбирает из обучающей части WikiText-2 128 окон по 2048 токенов. Число окон и число удалений `k` задаются независимо.

В [collect_gram](compress/model.py#L6-L18) регистрируем `collect` как обработчик, который PyTorch вызовет перед каждым проходом через выбранный `fc2`. Его первый вход `args[0]` — активации после ReLU.

$H$ — матрица активаций скрытого слоя для одного окна: все векторы $\vec a_n$ этого окна, поставленные рядом столбцами.

$$
H = \begin{pmatrix}\vec a_1 & \vec a_2 & \dots & \vec a_{2048}\end{pmatrix}
$$

- Строка $i$ — нейрон $i$, всего $p=3072$ строки.
- Столбец $n$ — токен $n$, всего 2048 столбцов.
- Элемент $H_{i,n}=a_{n,i}$ — активация нейрона $i$ на токене $n$ после ReLU, поэтому все числа неотрицательные.

В коде `args[0].reshape(-1, width)` располагает активации в форме `(2048, 3072)`, а `.T` транспонирует эту матрицу и даёт $H$ формы `(3072, 2048)`.

```python
def collect_gram(decoder, fc2, windows):
    width = fc2.in_features
    gram = fc2.weight.new_zeros((width + 1, width + 1), dtype=torch.float64)

    def collect(module, args):
        H = args[0].reshape(-1, width).T
        gram.add_(activation_gram(H))

    with fc2.register_forward_pre_hook(collect):
        for window in windows:
            decoder(input_ids=window.to(gram.device)[None], use_cache=False)
    return gram / len(windows)
```

В памяти достаточно держать сумму матриц Грама. Поскольку окна одинаковой длины, среднее по окнам равно среднему по всем токенам.

## 2. Строим матрицу Грама

[activation_gram](compress/merge.py#L8-L13) дописывает к $H$ снизу строку единиц. Так у каждого примера появляется постоянная координата для $t_{\mathrm{const}}$. Полученную матрицу обозначим $\tilde A$ (`A_tilde`), число примеров в окне — $N$.

$$
\tilde G = \frac{1}{N}\tilde A\tilde A^T.
$$

Элемент $\tilde G_{ik}$ — среднее произведение активаций нейронов $i$ и $k$. Последняя строка содержит средние активации, а в правом нижнем углу стоит единица. Для исходной ширины 3072 размер матрицы — $3073\times3073$.

```python
def activation_gram(H):
    n_examples = H.shape[1]
    H = H.to(dtype=torch.float64)
    ones = torch.ones((1, n_examples), dtype=H.dtype, device=H.device)
    A_tilde = torch.cat((H, ones), dim=0)
    return A_tilde @ A_tilde.T / n_examples
```

## 3. Добавляем демпфирование

Коэффициенты слияния — решение задачи наименьших квадратов. Когда нейроны почти повторяют друг друга, эта задача плохо обусловлена: лучшие $t_i$ получаются огромными и подгоняются под случайные отличия в калибровочных данных. Поэтому [damp_gram](compress/merge.py#L16-L19) прибавляет ко всей диагонали одно число $\mu$ — по умолчанию 1% среднего диагонального элемента. Это штраф за большие коэффициенты. Также матрица становится обратимой и в крайнем случае, когда один нейрон точно повторяет другой или всегда выдаёт ноль.

$$
\mu = 0{,}01\cdot\operatorname{mean}(\operatorname{diag}\tilde G),
\qquad \tilde G_\mu = \tilde G + \mu I.
$$

```python
def damp_gram(gram, damping):
    mu = damping * gram.diagonal().mean()
    identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return gram + mu * identity, mu
```

## 4. Выбираем нейрон с наименьшей ценой удаления

Обозначим обратную матрицу $M=\tilde G_\mu^{-1}$ (`gram_inv`). Для каждого нейрона [neuron_prices](compress/merge.py#L22-L24) вычисляет цену удаления с наилучшим слиянием:

$$
\Delta_j^\mu = \frac{\lVert\vec c_j\rVert^2}{M_{jj}}.
$$

В числителе — сумма квадратов весов столбца $j$ матрицы $W_2$. В знаменателе — соответствующий элемент диагонали $M$. Срез `[:-1]` исключает константу: её удалять нельзя.

```python
def neuron_prices(W2, gram_inv):
    return W2.square().sum(dim=0) / gram_inv.diagonal()[:-1]
```

При демпфировании цена - это средний квадрат изменения выхода MLP после слияния **плюс** штраф $\mu\lVert\vec c_j\rVert^2(1+\lVert\vec t\rVert^2)$, где $\vec t$ включает и $t_{\mathrm{const}}$. Штраф ограничивает рост коэффициентов, когда нейроны почти повторяют друг друга. Цена не измеряет изменение loss всей модели.

## 5. Распределяем вклад выбранного нейрона

[merge_neuron](compress/merge.py#L27-L35) берёт коэффициенты из столбца $j$ матрицы $M$. Для константы действует та же формула, только берём последнюю строку:

$$
t_i = -\frac{M_{ij}}{M_{jj}}\quad(i\ne j), \qquad
t_{\mathrm{const}} = -\frac{M_{\mathrm{const},j}}{M_{jj}}.
$$

Теперь применяем подстановку из начала разбора:

$$
\vec c_i' = \vec c_i + t_i\vec c_j, \qquad
\vec b_2' = \vec b_2 + t_{\mathrm{const}}\vec c_j.
$$

```python
def merge_neuron(W2, b2, gram_inv, j):
    keep = torch.arange(W2.shape[1], device=W2.device) != j
    inv_jj = gram_inv[j, j]
    t_neurons = -gram_inv[:-1, j][keep] / inv_jj
    t_const = -gram_inv[-1, j] / inv_jj
    c_j = W2[:, j]
    W2_merged = W2[:, keep] + c_j[:, None] * t_neurons
    b2_merged = b2 + t_const * c_j
    return W2_merged, b2_merged, keep
```

Маска `keep` оставляет все нейроны, кроме $j$. Запись `c_j[:, None]` превращает одномерный тензор в столбец. При умножении на `t_neurons` получаем сразу все поправки: по одному столбцу на каждый оставшийся нейрон.

## 6. Обновляем обратную матрицу

При фиксированном входе активации оставшихся нейронов не меняются: у каждого своя строка $W_1$ и своё смещение. Поэтому из $\tilde G_\mu$ достаточно вычеркнуть строку и столбец $j$. Но если просто вычеркнуть их из **обратной** матрицы $M$, получится неверный результат в общем случае.

Пусть $S$ — индексы всех оставшихся координат, включая константу. Тогда [update_inverse](compress/merge.py#L38-L41) получает новую обратную матрицу за одно внешнее произведение и вычитание:

$$
M_{\mathrm{new}} = M_{S,S} - \frac{M_{S,j}M_{j,S}}{M_{jj}}.
$$

```python
def update_inverse(gram_inv, j):
    keep = torch.arange(gram_inv.shape[0], device=gram_inv.device) != j
    correction = torch.outer(gram_inv[keep, j], gram_inv[j, keep]) / gram_inv[j, j]
    return gram_inv[keep][:, keep] - correction
```

## 7. Повторяем удаление внутри одного MLP

[prune_neurons](compress/merge.py#L44-L63) один раз вычисляет $\mu$ и обращает матрицу. Затем на каждом шаге заново считает цены: после слияния изменились и столбцы $W_2$, и обратная матрица. `argmin()` выбирает индекс самой низкой текущей цены.

```python
    W2, b2 = W2.double(), b2.double()
    gram_mu, _ = damp_gram(gram.double(), damping)
    gram_inv = torch.linalg.inv(gram_mu)
    remaining = torch.arange(W1.shape[0], device=W1.device)
    for _ in range(steps):
        j = neuron_prices(W2, gram_inv).argmin()
        W2, b2, keep = merge_neuron(W2, b2, gram_inv, j)
        remaining = remaining[keep]
        gram_inv = update_inverse(gram_inv, j)

    return W1[remaining], b1[remaining], W2, b2
```

Индекс `j` относится к текущему порядку нейронов. `remaining` хранит их исходные номера, поэтому в конце можно сразу выбрать нужные строки $W_1$ и элементы $\vec b_1$.

## 8. Создаём более узкие слои

Матрицу Грама и поправки к весам считаем в `fp64`, и прямой проход модели выполняем тоже в `fp64`. [linear64](compress/model.py#L20-L25) создаёт слой по размерам новой матрицы и копирует в него веса и смещение. В `nn.Linear` первым указывают число входов (столбцов), вторым — число выходов (строк).

```python
def linear64(weight, bias):
    rows, cols = weight.shape
    layer = torch.nn.Linear(cols, rows, device=weight.device, dtype=torch.float64)
    layer.weight.copy_(weight)
    layer.bias.copy_(bias)
    return layer.eval()
```

## 9. Проходим по всем блокам OPT-125M

[compress_opt](compress/model.py#L29-L50) заменяет `fc1` и `fc2` прямо в модели. Внутри одного MLP мы могли обновлять матрицу Грама без нового прохода. У следующего блока меняется сам вход, поэтому его активации собираем заново, уже после замены предыдущих слоёв.

```python
    decoder = model.model.decoder
    for block in decoder.layers:
        gram = collect_gram(decoder, block.fc2, windows)
        W1, b1, W2, b2 = prune_neurons(
            block.fc1.weight, block.fc1.bias, block.fc2.weight, block.fc2.bias, gram, k
        )
        block.fc1 = linear64(W1, b1)
        block.fc2 = linear64(W2, b2)
    model.config.ffn_dim -= k
    return model
```

`ffn_dim` — общая для всех блоков ширина скрытого слоя MLP. Уменьшаем её в конфигурации один раз на $k$, чтобы при загрузке сохранённой модели размеры слоёв совпали с размерами весов.
