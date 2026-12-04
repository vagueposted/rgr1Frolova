import sys
import argparse
from fractions import Fraction

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------
# Вспомогательные функции вывода
# ---------------------------------------------------------------

def fmt(x):
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    return f"{x.numerator}/{x.denominator}"


def show_matrix(M, title=None):
    if title:
        print(title)
    if not M:
        return
    cells = [[fmt(v) for v in row] for row in M]
    w = max(len(c) for row in cells for c in row)
    for row in cells:
        print("  [ " + "  ".join(c.rjust(w) for c in row) + " ]")


def show_vector(v, name="x"):
    for i, val in enumerate(v):
        print(f"  {name}{i + 1} = {fmt(val)}")


# ---------------------------------------------------------------
# Сюзерввод (без библиотек)
# ---------------------------------------------------------------

def forward_elimination(M):
    """
    Прямой ход метода Гаусса.
    Главный элемент: максимальный по модулю ненулевой элемент столбца.
    Строки переставляются при необходимости.
    Возвращает (матрица_ступенчатая, список_опорных_столбцов, список_перестановок).
    """
    M = [row[:] for row in M]
    rows = len(M)
    cols = len(M[0]) if rows else 0
    pivot_cols = []
    swaps = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        candidates = [i for i in range(r, rows) if M[i][c] != 0]
        if not candidates:
            continue
        p = max(candidates, key=lambda i: abs(M[i][c]))
        if p != r:
            M[r], M[p] = M[p], M[r]
            swaps.append((r, p))
        pv = M[r][c]
        for i in range(r + 1, rows):
            if M[i][c] != 0:
                f = M[i][c] / pv
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        pivot_cols.append(c)
        r += 1
    return M, pivot_cols, swaps


def reduce_to_rref(M, pivot_cols):
    """Обратный ход: приведение к ступенчатому виду с единицами на опорных местах."""
    M = [row[:] for row in M]
    for k, c in enumerate(pivot_cols):
        pv = M[k][c]
        M[k] = [x / pv for x in M[k]]
        for i in range(len(M)):
            if i != k and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[k])]
    return M


def rank_of(M):
    """Ранг матрицы через прямой ход с выбором главного элемента."""
    if not M or not M[0]:
        return 0
    _, pivots, _ = forward_elimination(M)
    return len(pivots)


def solve_by_inverse(A, b):
    """Метод обратной матрицы: x = A^(-1) * b, обратная матрица считается вручную."""
    n = len(A)
    M = [A[i][:] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    E, pivots, _ = forward_elimination(M)
    if len(pivots) < n or any(pivots[k] != k for k in range(n)):
        return None, None
    R = reduce_to_rref(E, pivots)
    inv = [row[n:] for row in R]
    x = [sum(inv[i][j] * b[j] for j in range(n)) for i in range(n)]
    return inv, x


def solve_gauss_own(A, b):
    """Метод Гаусса: ранги, классификация, частное решение, ФСР и общее решение."""
    n = len(A[0])
    Ab = [A[i][:] + [b[i]] for i in range(len(A))]

    print("\n--- Метод Гаусса (юзерввод) ---")
    E_A, piv_A, swaps_A = forward_elimination(A)
    E_Ab, piv_Ab, swaps_Ab = forward_elimination(Ab)
    rank_A = len(piv_A)
    rank_Ab = len(piv_Ab)

    if swaps_Ab:
        print("Перестановки строк при прямом ходе:", ", ".join(f"{i + 1}<->{j + 1}" for i, j in swaps_Ab))
    show_matrix(E_Ab, "Ступенчатый вид расширенной матрицы [A|b]:")
    print(f"\nrank(A) = {rank_A}")
    print(f"rank([A|b]) = {rank_Ab}")
    print(f"Число неизвестных n = {n}")

    if rank_A != rank_Ab:
        print("\nВывод: система несовместна, решений нет.")
        return

    R = reduce_to_rref(E_Ab, piv_Ab)

    if rank_A == n:
        print("\nВывод: система совместна, решение единственное.")
        x = [Fraction(0)] * n
        for k, c in enumerate(piv_Ab):
            x[c] = R[k][n]
        print("Решение:")
        show_vector(x)
        return

    free = [j for j in range(n) if j not in piv_Ab]
    print(f"\nВывод: система совместна, решений бесконечно много (свободных переменных: {len(free)}).")
    print("Свободные переменные:", ", ".join(f"x{j + 1}" for j in free))

    x_p = [Fraction(0)] * n
    for k, c in enumerate(piv_Ab):
        x_p[c] = R[k][n]
    print("\nЧастное решение (свободные переменные = 0):")
    show_vector(x_p)

    fss = []
    for f in free:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for k, c in enumerate(piv_Ab):
            v[c] = -R[k][f]
        fss.append(v)

    print("\nФундаментальная система решений (ФСР) однородной системы:")
    for idx, v in enumerate(fss, 1):
        print(f"  v{idx}:", "  ".join(fmt(t) for t in v))

    print("\nОбщее решение:")
    print("  X = X_частное + " + " + ".join(f"C{i + 1}*v{i + 1}" for i in range(len(fss))))
    print("  где C1, ..., Cк - произвольные действительные числа.")

    ok = all(sum(A[i][j] * x_p[j] for j in range(n)) == b[i] for i in range(len(A)))
    print("\nПроверка частного решения подстановкой:", "верно" if ok else "ошибка")


# ---------------------------------------------------------------
# Библиотечный режим (numpy) для проверки
# ---------------------------------------------------------------

def solve_lib(A, b):
    try:
        import numpy as np
    except ImportError:
        print("Для режима --lib установите numpy: pip install numpy")
        return

    Am = np.array([[float(x) for x in row] for row in A])
    bv = np.array([float(x) for x in b])
    n = Am.shape[1]
    Abm = np.column_stack([Am, bv])

    rank_A = np.linalg.matrix_rank(Am)
    rank_Ab = np.linalg.matrix_rank(Abm)
    print("\n--- Метод Гаусса (numpy, проверка) ---")
    print(f"rank(A) = {rank_A}, rank([A|b]) = {rank_Ab}, n = {n}")

    if rank_A != rank_Ab:
        print("Вывод: система несовместна, решений нет.")
        return
    if rank_A == n:
        x = np.linalg.solve(Am, bv)
        print("Вывод: решение единственное:")
        for i, val in enumerate(x):
            print(f"  x{i + 1} = {val:.10g}")
        return

    x_p = np.linalg.lstsq(Am, bv, rcond=None)[0]
    _, _, vt = np.linalg.svd(Am)
    null = vt[rank_A:]
    print(f"Вывод: решений бесконечно много, размерность ФСР = {null.shape[0]}")
    print("Частное решение:", ", ".join(f"{v:.10g}" for v in x_p))
    for idx, v in enumerate(null, 1):
        print(f"  v{idx}:", ", ".join(f"{t:.10g}" for t in v))


def inverse_lib(A, b):
    try:
        import numpy as np
    except ImportError:
        return None
    Am = np.array([[float(x) for x in row] for row in A])
    bv = np.array([float(x) for x in b])
    try:
        return np.linalg.inv(Am) @ bv
    except np.linalg.LinAlgError:
        return None


# ---------------------------------------------------------------
# Запуск решения
# ---------------------------------------------------------------

def run_system(A, b, lib_mode):
    m = len(A)
    n = len(A[0]) if m else 0
    print("\nСистема (m = %d уравнений, n = %d неизвестных):" % (m, n))
    show_matrix([A[i] + [b[i]] for i in range(m)], "Расширенная матрица [A|b]:")

    if lib_mode:
        solve_lib(A, b)
    else:
        solve_gauss_own(A, b)

    print("\n--- Метод обратной матрицы ---")
    if m != n:
        print("Метод обратной матрицы применим только к квадратной системе.")
        return

    if lib_mode:
        x = inverse_lib(A, b)
        if x is None:
            print("Матрица вырождена (det = 0) или numpy недоступен, обратной матрицы нет.")
        else:
            print("Решение через numpy.linalg.inv:")
            for i, val in enumerate(x):
                print(f"  x{i + 1} = {val:.10g}")
    else:
        inv, x = solve_by_inverse(A, b)
        if inv is None:
            print("Матрица вырождена (det = 0), обратной матрицы не существует.")
        else:
            show_matrix(inv, "Обратная матрица A^(-1):")
            print("Решение x = A^(-1) * b:")
            show_vector(x)


# ---------------------------------------------------------------
# Ввод данных
# ---------------------------------------------------------------

def parse_number(token):
    return Fraction(token.replace(",", "."))

BANNER = ("\nФлаги указываются при ЗАПУСКЕ программы, а не вводятся в неё:\n"
          "  python rgr1_Frolova.py --demo   - увидеть примеры\n"
          "  python rgr1_Frolova.py --lib    - режим с библиотекой numpy\n"
          "  python rgr1_Frolova.py --add-x  - добавить неизвестную к системе из файла\n"
          "При отсутствии свободных членов у матрицы введите 0 на их места")


def ask_int(prompt):
    """Читает целое положительное число; на мусор (в т.ч. '--lib') отвечает подсказкой."""
    while True:
        s = input(prompt).strip()
        if s.startswith("--"):
            print("Это флаг запуска, а не число. Выйдите (Ctrl+C) и запустите: python rgr1_Frolova.py", s)
            continue
        try:
            v = int(s)
            if v < 1:
                raise ValueError
            return v
        except ValueError:
            print("Нужно целое положительное число.")


def add_unknown(A):
    """Добавляет к системе ещё одну неизвестную (новый столбец коэффициентов)."""
    m, n = len(A), len(A[0])
    while True:
        tokens = input(f"Новая неизвестная x{n + 1}: введите {m} коэфф. (по одному на уравнение) через пробел: ").split()
        try:
            if len(tokens) != m:
                raise ValueError(f"нужно {m} чисел, получено {len(tokens)}")
            col = [parse_number(t) for t in tokens]
            break
        except ValueError as e:
            print("Ошибка:", e)
    return [A[i] + [col[i]] for i in range(m)]


def offer_add_unknown(A):
    while True:
        ans = input("Добавить ещё одну неизвестную x? (д/н): ").strip().lower()
        if ans not in ("д", "да", "y", "yes"):
            return A
        A = add_unknown(A)


def read_interactive():
    m = ask_int("введите кол-во строк: ")
    n = ask_int("введите кол-во неизвестных (кол-во членов строки - для матриц без своб. чл.): ")
    A, b = [], []
    for i in range(m):
        tokens = input(f"Уравнение {i + 1} ({n} коэффициентов и свободный член через пробел): ").split()
        if len(tokens) != n + 1:
            raise ValueError(f"в строке {i + 1} должно быть {n + 1} чисел, получено {len(tokens)}")
        vals = [parse_number(t) for t in tokens]
        A.append(vals[:n])
        b.append(vals[n])
    return A, b


def read_system_from_lines(lines):
    A, b = [], []
    width = None
    for lineno, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if width is None:
            width = len(tokens)
            if width < 2:
                raise ValueError("в строке должно быть хотя бы два числа")
        if len(tokens) != width:
            raise ValueError(f"строка {lineno}: ожидалось {width} чисел")
        vals = [parse_number(t) for t in tokens]
        A.append(vals[:-1])
        b.append(vals[-1])
    if not A:
        raise ValueError("файл не содержит данных")
    return A, b


DEMOS = [
    ("Несовместная система (rank(A) != rank([A|b]))",
     [[1, 1, 1], [1, 2, 3], [1, 3, 5]], [6, 11, 14]),
    ("Единственное решение",
     [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], [8, -11, -3]),
    ("Бесконечно много решений",
     [[1, 2, 1], [2, 4, 2]], [3, 6]),
]


def main():
    p = argparse.ArgumentParser(description="СЛАУ: метод Гаусса и метод обратной матрицы")
    p.add_argument("--lib", action="store_true", help="библиотечный (numpy) для проверки")
    p.add_argument("--demo", action="store_true", help="запустить три примера")
    p.add_argument("--file", metavar="ФАЙЛ", help="читать систему из файла")
    p.add_argument("--add-x", action="store_true", help="предложить добавить неизвестную (для --file)")
    args = p.parse_args()

    print(BANNER)
    print("Режим:", "библиотечный (numpy)" if args.lib else "ввод юзера")

    try:
        if args.demo:
            for title, A, b in DEMOS:
                print("\n" + "=" * 60 + f"\nПример: {title}")
                run_system([[Fraction(x) for x in r] for r in A],
                           [Fraction(x) for x in b], args.lib)
            return

        try:
            if args.file:
                with open(args.file, encoding="utf-8") as f:
                    A, b = read_system_from_lines(f.readlines())
            else:
                A, b = read_interactive()
        except (ValueError, OSError) as e:
            print("Ошибка ввода:", e)
            return

        if args.add_x or not args.file:
            A = offer_add_unknown(A)

        run_system(A, b, args.lib)

    except Exception:
        import traceback
        print("\nПрограмма завершилась с ошибкой:")
        traceback.print_exc()
    finally:
        if not args.file and not args.demo:
            input("\nНажмите Enter для выхода...")


if __name__ == "__main__":
    main()
