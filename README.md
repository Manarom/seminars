# Семинары по матлаб, джулия и приложениям. 

Семинары в формате интерактивных ноутбуков для MATLAB это livescript, для Julia  - Pluto.

Чтобы пользоваться ноутбуками Pluto на Julia,  необходимо:

1. Установить язык [julia](https://julialang.org/downloads/)
2. Запустить julia и в консоли (REPL) установить [Pluto.jl](https://plutojl.org)
```julia
import Pkg
Pkg.add("Pluto.jl")
using Pluto
Pluto.run()
```
Последняя команда запускает локальный сервер ноутбуков (обычно на  http://localhost:1234/) в браузере.
После запуска сервера можно открывать и запускать ноутбуки.

Ниже приведено содержание предыдущих семинаров со ссылками на файлы ноутбуков и их статические в формате pdf.

## Содержание:
-----------------
### Основы матлаб

Семинар 1. Базовые типы МАТЛАБ [pdf](./basics/sem1_4/pdfs/sem1.pdf),[mlx](./basics/sem1_4/sem1.mlx)

Семинар 2. Арифметические операции над массивами и инструменты языка для управления потоком выполнения программы  [pdf](./basics/sem1_4/pdfs/sem2.pdf),[mlx](./basics/sem1_4/sem2.mlx)

Семинар 3. Контейнеры для работы с разнотипными данными  [pdf](./basics/sem1_4/pdfs/sem3.pdf),[mlx](./basics/sem1_4/sem3.mlx)

Семинар 4. Контейнеры для работы с разнотипными данными (продолжение)  [pdf](./basics/sem1_4/pdfs/sem4.pdf),[mlx](./basics/sem1_4/sem4.mlx)

Семинар 5. Работа с файлами, папками и пространством имен матлаб [pdf](./basics/sem5_6/pdfs/sem5.pdf),[mlx](./basics/sem5_6/sem5.mlx)

Семинар 6. Скрипты и функции [pdf](./basics/sem5_6/pdfs/sem6.pdf),[mlx](./basics/sem5_6/sem6.mlx)

-----------------

### Линейная регрессия

Семинар 7. Линейная регрессия с точки зрения линейной алгебры [pdf](./applications/LinearRegression/sem7_10/pdfs/sem7.pdf),[mlx](./applications/LinearRegression/sem7_10/sem7.mlx)

Семинар 8. Линейная регрессия и основы статистики (начало) [pdf](./applications/LinearRegression/sem7_10/pdfs/sem8.pdf),[mlx](./applications/LinearRegression/sem7_10/sem8.mlx)

Семинар 9. Линейная регрессия с точки зрения статистики [pdf](./applications/LinearRegression/sem7_10/pdfs/sem9.pdf),[mlx](./applications/LinearRegression/sem7_10/sem9.mlx)

Семинар 10. Принцип максимального правдоподобия и линейная регрессия с весами [pdf](./applications/LinearRegression/sem7_10/pdfs/sem10.pdf),[mlx](./applications/LinearRegression/sem7_10/sem10.mlx)

---------------------

### Метод анализа главных компонент

Семинар 11. Метод анализа главных компонент. Векторные пространства [pdf](./applications/PrincipalComponentAnalysis/sem11_14/pdfs/sem11.pdf),[mlx](./applications/PrincipalComponentAnalysis/sem11_14/sem11.mlx)

Семинар 12. Сингулярное и спектральное разложения матриц [pdf](./applications/PrincipalComponentAnalysis/sem11_14/pdfs/sem12.pdf),[mlx](./applications/PrincipalComponentAnalysis/sem11_14/sem12.mlx)

Семинар 13. Сингулярное разложение матрицы эксперимента и спектральное разложении матрицы ковариции [pdf](./applications/PrincipalComponentAnalysis/sem11_14/pdfs/sem13.pdf),[mlx](./applications/PrincipalComponentAnalysis/sem11_14/sem13.mlx)

Семинар 14. Теорема Экхарта-Янга и сжатие изображений [pdf](./applications/PrincipalComponentAnalysis/sem11_14/pdfs/sem14.pdf),[mlx](./applications/PrincipalComponentAnalysis/sem11_14/sem14.mlx)

-------------------------------------

### Нелинейная оптимизация без ограничений

Семинар 15. Метод градиентного поиска [pdf](./applications/UnconstrainedOptimization/sem15_17/pdfs/sem15.pdf),[mlx](./applications/UnconstrainedOptimization/sem15_17/sem15.mlx)

Семинар 16. Решение задачи метода наименьших квадратов итерационными методами [pdf](./applications/UnconstrainedOptimization/sem15_17/pdfs/sem16.pdf),[mlx](./applications/UnconstrainedOptimization/sem15_17/sem16.mlx) 

Семинар 17. Метод Ньютона и Гаусса-Ньютона. [pdf](./applications/UnconstrainedOptimization/sem15_17/pdfs/sem17.pdf),[mlx](./applications/UnconstrainedOptimization/sem15_17/sem17.mlx) 

-------------------------------------

### Введение в интерполяцию

Семинар 18. Введение в интерполяцию. [pdf](./applications/Interpolation/sem18_19/pdfs/sem18.pdf),[mlx](./applications/Interpolation/sem18_19/sem18.mlx) 

Семинар 19. Введение в интерполяцию. Сплайны. [pdf](./applications/Interpolation/sem18_19/pdfs/sem19.pdf),[mlx](./applications/Interpolation/sem18_19/sem19.mlx) 

-------------------------------------

### Основы матлаб

Семинар 20. Объектно-ориентированное программирование. [pdf](./basics/sem20_21/pdfs/sem20.pdf),[mlx](./basics/sem20_21/sem20.mlx)

Семинар 21. ООП. Пример. Итераторы. [pdf](./basics/sem20_21/pdfs/sem21.pdf),[mlx](./basics/sem20_21/sem21.mlx)

------------------------------------
## Метод инвариантного погружения

Семинар 22. Метод инвариантного погружения. [pdf](./applications/InvariantEmbedding/sem22/pdfs/sem22.pdf),[mlx](./applications/InvariantEmbedding/sem22/sem22.mlx)

-------------------------------------

### Нелинейная оптимизация с ограничениями

Семинар 23 (Julia). Использование полиномов Бернштейна для оптимизации с ограничениями. [pdf](./applications/ConstraintOptimization/sem23/pdfs/sem23.pdf),[jl](./applications/ConstraintOptimization/sem23/sem23.jl)

--------------------------------------
### Обратные задачи теплопроводности

Семинар 24. Постановка обратных задач. Некорректность. Метод регуляризации Тихонова. [pdf](./applications/InverseHeatTransfer/sem24/pdfs/sem24.pdf), [mlx](./applications/InverseHeatTransfer/sem24/sem24.mlx)

Семинар 25. Принцип максимального правдоподобия. Регуляризация при нелинейной оптимизации и метод Левенберга-Марквардта [pdf](./applications/InverseHeatTransfer/sem25/pdfs/sem25.pdf), [mlx](./applications/InverseHeatTransfer/sem25/sem25.mlx)

Семинар 26. Погрешность регрессии. Оценка правильности выбранной модели. Задача планирования эксперимента [pdf](./applications/InverseHeatTransfer/sem26/pdfs/sem26.pdf), [mlx](./applications/InverseHeatTransfer/sem26/sem26.mlx)

Семинар 27. Метод конечных разностей для решения нестационарного уравнения теплопроводности часть 1 [pdf](./applications/InverseHeatTransfer/sem27/pdfs/sem27.pdf), [mlx](./applications/InverseHeatTransfer/sem27/sem27.mlx)

Семинар 28. Метод конечных разностей для решения нестационарного уравнения теплопроводности часть 2 [pdf](./applications/InverseHeatTransfer/sem27/pdfs/sem27.pdf), [mlx](./applications/InverseHeatTransfer/sem27/sem27.mlx)

--------------------------------------
### Термокинетика

Семинар 29. Методы решения обыкновенных дифференциальных уравнений. [pdf](./applications/Thermokinetics/pdfs/sem29.pdf), [jl](./applications/Thermokinetics/sem29/sem29.jl)


--------------------------------------
### Обратные задачи теплопроводности

Семинар 31. Анализ чувствительности методом прямого дифференцирования [pdf](./applications/InverseHeatTransfer/sem31/pdfs/sem31.pdf), [jl](./applications/InverseHeatTransfer/sem31/sem31.jl)

--------------------------------------
### Теория оптимального управления 

Семинар 32. Основные понятия теории управления [pdf](./applications\OptimialControlTheory\sem32\pdfs\sem32.pdf) , [jl](./applications\OptimialControlTheory\sem32\sem32.jl)