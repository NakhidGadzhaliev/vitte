import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


def round_to_hundreds(value: int) -> int:
    """Округление целого числа до сотен по математическому правилу."""
    sign = 1 if value >= 0 else -1
    return sign * int(math.floor(abs(value) / 100 + 0.5) * 100)


def generate_series(count: int = 1000, min_value: int = -10000, max_value: int = 10000) -> pd.Series:
    """Генерация исходного набора целых чисел и формирование Series."""
    data = np.random.randint(min_value, max_value + 1, size=count)
    return pd.Series(data, name="Исходные значения")


def check_data_quality(series: pd.Series, min_value: int = -10000, max_value: int = 10000) -> dict:
    """Проверка отсутствия пустых, некорректных и выходящих за диапазон значений."""
    numeric_series = pd.to_numeric(series, errors="coerce")
    missing_count = int(series.isna().sum())
    invalid_type_count = int(numeric_series.isna().sum() - missing_count)
    valid_numeric = numeric_series.dropna()
    out_of_range_count = int(((valid_numeric < min_value) | (valid_numeric > max_value)).sum())

    return {
        "Пустые значения": missing_count,
        "Некорректные типы данных": invalid_type_count,
        "Значения вне диапазона": out_of_range_count,
    }


def clean_data(series: pd.Series, min_value: int = -10000, max_value: int = 10000) -> pd.Series:
    """Проверка и очистка данных от цифрового мусора."""
    series = pd.to_numeric(series, errors="coerce")
    series = series.dropna().astype(int)
    series = series[(series >= min_value) & (series <= max_value)]
    series = series.reset_index(drop=True)
    series.name = "Исходные значения"
    return series


def calculate_statistics(series: pd.Series) -> dict:
    """Расчет стандартных числовых характеристик."""
    value_counts = series.value_counts()
    duplicated_values_count = int((value_counts > 1).sum())
    duplicated_elements_count = int(series.duplicated(keep=False).sum())
    mean_value = float(np.mean(series))
    squared_deviations = np.power(series - mean_value, 2)
    standard_deviation = math.sqrt(float(np.mean(squared_deviations)))

    return {
        "Количество элементов": int(series.count()),
        "Минимальное значение": int(series.min()),
        "Максимальное значение": int(series.max()),
        "Сумма чисел": int(series.sum()),
        "Среднеквадратическое отклонение": standard_deviation,
        "Количество повторяющихся значений": duplicated_values_count,
        "Количество элементов, входящих в повторы": duplicated_elements_count,
    }


def create_dataframe(series: pd.Series) -> pd.DataFrame:
    """Формирование DataFrame с исходными и отсортированными данными."""
    ascending = series.sort_values(ascending=True).reset_index(drop=True)
    descending = series.sort_values(ascending=False).reset_index(drop=True)

    return pd.DataFrame({
        "Исходные значения": series.reset_index(drop=True),
        "Сортировка по возрастанию": ascending,
        "Сортировка по убыванию": descending,
    })


def save_statistics(statistics: dict) -> None:
    """Вывод результатов в консоль и сохранение в текстовый файл."""
    lines = ["Результаты статистического анализа набора данных SimpleAnalysis", ""]

    for name, value in statistics.items():
        if isinstance(value, float):
            line = f"{name}: {value:.4f}"
        else:
            line = f"{name}: {value}"
        print(line)
        lines.append(line)

    (RESULTS_DIR / "statistics.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_source_series(series: pd.Series) -> None:
    """Построение линейного графика исходных данных."""
    plt.figure(figsize=(12, 6))
    plt.plot(series.index, series.values)
    plt.title("Линейный график исходных данных")
    plt.xlabel("Номер элемента")
    plt.ylabel("Значение")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "line_plot.png", dpi=300)
    plt.close()


def plot_histogram(series: pd.Series) -> None:
    """Построение гистограммы значений, округленных до сотен."""
    rounded_values = series.apply(round_to_hundreds)

    plt.figure(figsize=(12, 6))
    plt.hist(rounded_values, bins=30, edgecolor="black")
    plt.title("Гистограмма значений, округленных до сотен")
    plt.xlabel("Значение")
    plt.ylabel("Количество")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "histogram.png", dpi=300)
    plt.close()


def plot_sorted_values(dataframe: pd.DataFrame) -> None:
    """Построение двух линейных графиков отсортированных значений на одном поле."""
    plt.figure(figsize=(12, 6))
    plt.plot(dataframe.index, dataframe["Сортировка по возрастанию"], label="По возрастанию")
    plt.plot(dataframe.index, dataframe["Сортировка по убыванию"], label="По убыванию")
    plt.title("Сравнение отсортированных значений")
    plt.xlabel("Номер элемента")
    plt.ylabel("Значение")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "sorted_plot.png", dpi=300)
    plt.close()


def main() -> None:
    source_series = generate_series()
    quality_report = check_data_quality(source_series)
    clean_series = clean_data(source_series)

    clean_series.to_csv(DATA_DIR / "dataset.csv", index=False, header=True, encoding="utf-8-sig")

    statistics = calculate_statistics(clean_series)
    statistics.update(quality_report)
    save_statistics(statistics)

    dataframe = create_dataframe(clean_series)
    dataframe.to_csv(DATA_DIR / "dataframe.csv", index=False, encoding="utf-8-sig")

    plot_source_series(clean_series)
    plot_histogram(clean_series)
    plot_sorted_values(dataframe)

    print("\nФайлы сохранены:")
    print(f"- {DATA_DIR / 'dataset.csv'}")
    print(f"- {DATA_DIR / 'dataframe.csv'}")
    print(f"- {RESULTS_DIR / 'statistics.txt'}")
    print(f"- {PLOTS_DIR / 'line_plot.png'}")
    print(f"- {PLOTS_DIR / 'histogram.png'}")
    print(f"- {PLOTS_DIR / 'sorted_plot.png'}")


if __name__ == "__main__":
    main()
