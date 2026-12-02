import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)
    :param min_samples_leaf: минимальное число объектов в каждой ветви

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    values = np.asarray(feature_vector, dtype=float)
    targets = np.asarray(target_vector)
    order = np.argsort(values)
    values = values[order]

    left_sizes = np.flatnonzero(values[1:] != values[:-1]) + 1
    valid = (left_sizes >= min_samples_leaf) & (len(values) - left_sizes >= min_samples_leaf)
    left_sizes = left_sizes[valid]
    if left_sizes.size == 0:
        return np.array([]), np.array([]), None, None

    right_sizes = len(values) - left_sizes
    thresholds = (values[left_sizes - 1] + values[left_sizes]) / 2

    positives = np.cumsum(targets[order] == targets[0])
    left_positive = positives[left_sizes - 1]
    right_positive = positives[-1] - left_positive
    left_impurity = left_positive * ((left_sizes - left_positive) / left_sizes)
    right_impurity = right_positive * ((right_sizes - right_positive) / right_sizes)
    ginis = (-2 / len(values)) * (left_impurity + right_impurity)

    best_gini = ginis.max()
    best = np.flatnonzero(ginis >= best_gini - 4 * np.spacing(abs(best_gini)))[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if (
            np.all(sub_y == sub_y[0])
            or (self._max_depth is not None and depth >= self._max_depth)
            or len(sub_y) < max(self._min_split, 2 * self._min_leaf)
        ):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                sorted_categories = sorted(counts, key=lambda key: clicks[key] / counts[key])
                categories_map = {key: rank for rank, key in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[key] for key in sub_X[:, feature]])
            else:
                raise ValueError

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, self._min_leaf)
            if threshold is None:
                continue
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = [key for key, rank in categories_map.items() if rank < threshold]
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        def sample_count(value, default):
            if value is None:
                return default
            if isinstance(value, (float, np.floating)) and 0 < value <= 1:
                return max(default, int(np.ceil(value * len(y))))
            if isinstance(value, (int, np.integer)) and value >= default:
                return value
            raise ValueError(f"Expected an integer >= {default} or a fraction in (0, 1]")

        self._min_split = sample_count(self._min_samples_split, 2)
        self._min_leaf = sample_count(self._min_samples_leaf, 1)
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
