### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 0c7bad90-f2f4-11f1-9402-8bd30ee856e5
begin 
	topic_folder = abspath(joinpath(@__DIR__ , ".."  ))
	import Pkg
	Pkg.activate(topic_folder)
	using Revise
	using Plots 
	using PlutoUI 
	using OrdinaryDiffEq
	using ScaledPolynomials
	using StaticArrays
	using BenchmarkTools
	using HypertextLiteral
	using InverseHeatTransfer
	using BenchmarkTools
	using Optimization , OptimizationOptimJL
	using CustomPlutoFunctions
end

# ╔═╡ d1f5c029-578a-4f99-b7f4-935939c748b8
md"""
##### Прямое дифференцирование конечно-разностной схемы по параметрам коэффициентов оптимизации (нужно для расчета градиента при решении коффициентной обратной задачи) 

Для примера рассмотрим конечно-разностную схему второго порядка по времени и координате ( схема Кранка-Николсона, подробно разные схемы рассматривались на семинаре 27)

```math

C^m\vec{T}^{m+1} = N^m\vec{T}^m + \vec{b}^m

```

``m`` - это индекс момента времени, то есть, вектор ``\vec{T}^m`` - это соответственно распределение температуры по толщине образца в ``m``- й момент времени. Соотвественно данная система уравнений решается итерационно в цикле, стартую с моменты времени ``t_1 = 0.0``, в который распределение температуры по толщине задается начальными условиями. Помимо решения данной системы, также на каждом шаге применяются граничные условия которые меняют первые и последние строки матриц и вектор нелинейной части.


Сами матрицы выражаюстя следующим образом:

```math 

{C}^m = [
\matrix{
1 + F_{1}^m & - \frac{1}{2}F_{1}^m & 0 & \cdots & 0 \cr
-\frac{1}{2}F_{2}^m & 1 + F_{2}^m & -\frac{1}{2}F_{2}^m & \cdots & 0 \cr
0 & -\frac{1}{2}F_{3}^m & 1 + F_{3}^m & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & -\frac{1}{2}F_{N-1}^m \cr
0 & 0 & 0 & -\frac{1}{2}F_{N}^m & 1 + F_{N}^m
}
]
```

и

```math

N^m = [
\matrix{
1 - F_{1}^m & \frac{1}{2}F_{1}^m & 0 & \cdots & 0 \cr
\frac{1}{2}F_{2}^m & 1 - F_{2}^m & \frac{1}{2}F_{2}^m & \cdots & 0 \cr
0 & \frac{1}{2}F_{3}^m & 1 - F_{3}^m & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & \frac{1}{2}F_{N-1}^m \cr
0 & 0 & 0 & \frac{1}{2}F_{N}^m & 1 - F_{N}^m
}
]
```

"""

# ╔═╡ ffe68d09-313c-4e70-99f4-ab6c288bfd53
md"""
нелинейный член:

```math 
[\vec{b}^m(\vec{T}^m)]_n= F_{n}^m \phi_{n}^m (T^{m}_{n-1} - T^{m}_{n+1})^2
```

Который также может быть записан в матричной форме через ``\circ`` произведение Адамара (поэлементное умножение матриц)

Существенным образом зависит от параметров оптимизации.

```math 
\vec{b}^m(\vec{T}^m)= \vec{F}^{m}\circ\vec{\phi}^{m}\circ(D\vec{T}^m\circ D\vec{T}^m)
```

``F_{n}^m(\vec{p} , \vec{T}^m) = \frac{a_{n}^m\Delta t}{\Delta x^2}`` - число Фурье, зависит от параметров ``\vec{p}``, определяющих температурную зависимость свойств материала, и предыдущего распределения температур по толщине ``\vec{T}^m``

``\phi_{n}^m(\vec{p} , \vec{T}^m)  = \frac{{\lambda '}_n^m}{4\lambda_n^m}`` - коэффициент нелинейной части

"""

# ╔═╡ 5b69c36d-7bff-4ab2-b585-b46866ebb6f2
md"""
##### Дифференцирование конечно-разностной схемы

Чтобы получить уравнение для столбца матрицы чувствительности ``\vec{J}^m_i= \frac{d \vec{T}^m}{d p_i}`` (далее индекс координаты писать не будем , p_i), продифференцируем исходную конечно-разностную схему Кранка-Николсона по параметру ``p``:

```math 
C^m \vec{T}^{m+1} = N^m \vec{T}^m + \vec{b}^m
```

Следует обратить внимание, что здесь опять стоит полная производная, то есть, мы должны будем учитывать не только изменение, вызванные изменением параметров системы в явном виде, но и изменения самой температуры за счет этого изменения параметров, то есть, использовать правило цепного дифференцирования.

Chain-rules:

```math 

\frac{df(x(t),y(t))}{dt} = \frac{\partial f}{\partial x} \frac {dx}{dt} + \frac{\partial f}{\partial y} \frac {dy}{dt} 
```

Если переменная ``t`` входит в явном виде, то chain-rule дает нам:

```math 
\frac{df(t, x(t))}{dt} = \frac{\partial f}{\partial t} \frac {dt}{dt} + \frac{\partial f}{\partial x} \frac {dx}{dt} =  \frac{\partial f}{\partial t}  + \frac{\partial f}{\partial x} \frac {dx}{dt}
```

В непрерывном варианте прямого дифференцирования (семинар 31), мы получали систему УЧП из собственно основного уравнения и уравнений для каждой из производных по переменной оптимизации. когда мы дифференцируем проекцию оператора на конечно-разностную сетку, мы ожидаем получичть 
"""

# ╔═╡ 6e8323b4-5582-4f75-8eb4-611db0c24484
md"""


###### 1. Общий вид шага по времени
Применяя правило дифференцирования произведения к обеим частям уравнения, получаем:

```math 

C^m \frac{d\vec{T}^{m+1}}{d p} + \frac{d C^m}{d p} \vec{T}^{m+1} = N^m \frac{ \vec{T}^m}{d p} + \frac{d N^m}{d p} \vec{T}^m + \frac{d \vec{b}^m}{d p}
```

Перегруппировав слагаемые относительно искомого вектора ``\vec{J}^{m+1}``, получаем итерационную схему:

```math 
C^m \vec{J}^{m+1} = N^m \vec{J}^m + \left[ \frac{d N^m}{d p} \vec{T}^m - \frac{d C^m}{d p} \vec{T}^{m+1} + \frac{d \vec{b}^m}{d p} \right]
```

"""

# ╔═╡ 843ddb98-f28a-4b2c-baa1-5725b28d2a28
md"""

###### 2. Производные матриц системы
Матрицы производных ``\frac{d C^m}{d p}`` и ``\frac{d N^m}{d p}`` сохраняют **трехдиагональную структуру** исходных матриц (а это значит что можно испольовать быстрые алгоритмы), где вместо коэффициентов ``F_n^m`` стоят их производные по параметру. 


Но прежде, чем их дифференцировать удобно переписать их в более компактной форме:

```math 
C = I - \frac{1}{2}diag(\vec{F})L
```

```math 
N = I + \frac{1}{2}diag(\vec{F})L
```

``diag(\vec{F})`` - операция диагонализации  , ``\vec{F}`` - вектор чисел Фурье для каждой температуры в предыдущий момент времени, далее будем обозначать через произведение Адамара:

``diag(\vec{F})L \equiv \vec{F} ∘ L``

И в матлабе и в джулии произведение векора на матрицу через точку ``a.*A`` дает как раз умножение ``diag(\vec{F})L`` 

``L``  - постоянная матрица:

```math 
L = \matrix{
-2 & 1 & 0 & \cdots & 0 \cr
1 & -2 & 1 & \cdots & 0 \cr
0 & 1 & -2 & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & 1 \cr
0 & 0 & 0 & 1 & -2
}
```


"""

# ╔═╡ b23406a3-7025-42e1-8141-e7bb2ef4877b
 begin 
	a = [1,2,3]
	  A = ones(3,3)
	@show a.*A
	  @show A .*a
 end

# ╔═╡ 4d0d56f2-2012-43cf-ad54-b7da955af49d
md"""


```math 
\frac{d C^m}{d p} = -\frac{1}{2}\frac{d\vec{F}}{dp} ∘ L 
```

```math

\frac{d N^m}{d p} = \frac{1}{2}\frac{d\vec{F}}{dp} ∘ L 
```
```math 
F_{n}^m(\vec{p}) = \frac{a_{n}^m\Delta t}{\Delta x^2} 
```

Мы уже считали формулу для  дифференцирования температуропроводности в семинаре по анализу чувствительности (семинар 31)

```math 
\frac{d F_{n}^m}{d p} = \frac{\partial \vec{F}}{\partial p} + \frac{\partial F_n^m}{\partial T} \frac{dT}{dp}
```

В векторной записи:

```math 
\frac{d \vec{F}^m}{d p} = \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m
```

Например, при дифференцировании только по параметрам теплопроводности выражение для числа Фурье пример вид:

```math 
\frac{d \vec{F}^m}{d p_i}  = \frac{\Delta t}{\Delta x^2} [\frac{1}{C(T)} \frac {\partial \lambda}{\partial  p_i} + \frac  {\lambda'C - C'\lambda}{C^2}\frac{d T}{d p_i} ]
```

"""

# ╔═╡ f290a9fb-053b-4db9-8c50-c95d14af4a5a
md"""

Подставив в запись получим:

``\frac{d C^m}{d p} = -\frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ L ``


``\frac{d N^m}{d p} = \frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ L``


``C^m \vec{J}^{m+1} = N^m \vec{J}^m +  \frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ L \vec{T}^m + ``

`` + \frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ L \vec{T}^{m+1} + \frac{d \vec{b}^m}{d p} ``

``C^m \vec{J}^{m+1} = N^m \vec{J}^m +  \frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ (L [ \vec{T}^m +\vec{T}^{m+1}]) + \frac{d \vec{b}^m}{d p} ``

"""

# ╔═╡ ee7c6313-16db-453f-80db-6f2af77ab694
md"""
Окончательно получим выражение для вектор-столбца матрицы Якоби
```math
C^m \vec{J}^{m+1} = \left[N^m + \frac{1}{2}\mathrm{diag}\!\left(\frac{\partial \vec{F}^m}{\partial T} \circ L(\vec{T}^m + \vec{T}^{m+1})\right)\right]\vec{J}^m +
```
```math
 +\frac{1}{2}\left[\frac{\partial \vec{F}^m}{\partial p} \circ L(\vec{T}^m + \vec{T}^{m+1})\right] + \frac{d \vec{b}^m}{d p}
```

"""

# ╔═╡ 8d043e4f-d8fd-4abf-a134-3037c4b88f57
md"""

###### 3. Дифференцирование нелинейного вектора источника
Для компонент вектора ``[\vec{b}^m]_n = F_{n}^m \phi_{n}^m (T^{m}_{n-1} - T^{m}_{n+1})^2`` производная по параметру вычисляется по цепному правилу:

``\frac{d[\vec{b}^m]_n}{d p} = \frac{d F_n^m}{d p} \phi_n^m (T_{n-1}^m - T_{n+1}^m)^2 + ``
``F_n^m\frac{d \phi_n^m}{d p}(T_{n-1}^m - T_{n+1}^m)^2 +  2 F_n^m \phi_n^m (T_{n-1}^m - T_{n+1}^m) \cdot (J_{n-1}^m - J_{n+1}^m)``

Нелинейный член можно переписать в векторной форме:

```math 
\vec{b}^m(\vec{T}^m)= \mathrm{diag}(\vec{F}^{m}\circ\vec{\phi}^{m})(D\vec{T}^m\circ D\vec{T}^m)
```

```math
D = 
\left[ \matrix{
0 & 1 & 0 & \cdots & 0 \cr
1 & 0 & -1 & \cdots & 0 \cr
\vdots & & \ddots & \ddots & \vdots \cr
0 & \cdots & 1 & 0 & -1 \cr
0 & \cdots & \cdots & 0 & -1
}\right]
``` 

Матрица ``D`` - это матрица оператора первой производной (центрально - симметричной конечной разности )

"""

# ╔═╡ a662dc78-ec10-433d-b716-bc69c3283538
md"""

Система уравнений для координат вектора нелинейной части удобно переписать в векторном виде :

```math 
\frac{d\vec{b}^m}{d p} = \frac{d \vec{F}^m}{d p} ∘ \vec{ \phi }^m \circ (D\vec{T}^m\circ D\vec{T}^m) + \vec{F}^m \circ \frac{d \vec{\phi}^m}{d p}∘(D\vec{T}^m\circ D\vec{T}^m) +
```
```math
+  2 \vec{F}^m \circ \vec{\phi}^m \circ D\vec{T}^m \circ D\vec{J}^m
```

Распишем производные по траектории для числа фурье и нелинейной компоненты:

``\frac{d \vec{F}^m}{d p} = \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m``

``\frac{d\vec{\phi ^m}}{dp} = \frac{\partial \vec{\phi}^m }{\partial p} + \frac{\partial \vec{\phi}^m}{\partial T} ∘ \vec{J}^m``

И подставим их в выражение для производной:

``\frac{d\vec{b}^m}{d p} =  \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{ \phi }^m \circ (D\vec{T}^m\circ D\vec{T}^m) ∘ \vec{J}^m + \frac{\partial \vec{F}^m }{\partial p} ∘ \vec{ \phi }^m \circ (D\vec{T}^m\circ D\vec{T}^m) + ``

``+ \frac{\partial \vec{ϕ}^m}{\partial T} ∘ \vec{ F }^m \circ (D\vec{T}^m\circ D\vec{T}^m) ∘ \vec{J}^m + \frac{\partial \vec{ϕ}^m }{\partial p} ∘ \vec{ F }^m \circ (D\vec{T}^m\circ D\vec{T}^m) + ``
`` + 2 \vec{F}^m \circ \vec{\phi}^m \circ D\vec{T}^m \circ D\vec{J}^m``



"""

# ╔═╡ c7507865-c96a-4097-9a54-8a2a6b5d3a74
md"""

В более компактной форме, учитывая, что :

``\frac{∂ }{\partial \xi}(\vec{F}^m \circ \vec{\phi}^m) = \frac{\partial \vec{F}^m}{\partial \xi} ∘ \vec{ \phi }^m + \frac{\partial \vec{ϕ}^m }{\partial \xi} ∘ \vec{ F }^m`` 

Получаем окончательное выражение для производной нелинейной части:

```math 
\frac{d\vec{b}^m}{d p} = [ diag(\frac{\partial}{\partial T}(\vec{F}^m \circ \vec{\phi}^m) \circ (D\vec{T}^m\circ D\vec{T}^m))  +      2 \vec{F}^m \circ \vec{\phi}^m \circ D\vec{T}^m \circ D    ]\vec{J}^m + 
```
```math
+ \frac{\partial}{\partial p}(\vec{F}^m \circ \vec{\phi}^m) \circ (D\vec{T}^m\circ D\vec{T}^m)
```

"""

# ╔═╡ d00bd523-e1be-43a4-aff2-d85da255df15
md""" 
#### 4.Полная система в матричной форме

Теперь , после того как мы посчитали выражение для нелинейной части, мы можем, наконец, написать выражение для стобца матрицы якоби нашей задачи (я вернул линдекс переменной, по которой производилось дифференцирование)  и подставил выражение для матрицы $N^m = I + \frac{1}{2}\vec{F}^m \circ L$ :

```math
 C^m\vec{J}^{m+1}_i = A(\vec{T}^m , \vec{T}^{m+1} )\vec{J}^m_i + \vec{S}_i^m
```

``
 A^{m+1 ,m} =[ I + \frac{1}{2}\vec{F}^m\circ L + ``

``+ \mathrm{diag}\!\left(\frac{1}{2}\frac{\partial \vec{F}^m}{\partial T} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \frac{\partial}{\partial T}(\vec{F}^m \circ \vec{\phi}^m) \circ (D\vec{T}^m\circ D\vec{T}^m)\right) + ``
``+  2 \vec{F}^m \circ \vec{\phi}^m \circ D\vec{T}^m \circ D]  
``

``\vec{S}_i^m = \frac{1}{2}\frac{\partial \vec{F}^m}{\partial p_i} \circ L(\vec{T}^m + \vec{T}^{m+1})+  \frac{\partial}{\partial p_i}(\vec{F}^m \circ \vec{\phi}^m) \circ (D\vec{T}^m\circ D\vec{T}^m)``
"""

# ╔═╡ c7a2454d-7b27-4cfb-b025-636017e526f2
md"""

Выражение для матрицы A можно переписать, сгруппировав слагаемые по структуре операторов (выделив диагональную часть и пространственные разностные операторы $L$ и $D$), и получить более компактную запись оператора перехода:

```math
\begin{aligned} A^{m+1 | m} &= I + \mathrm{diag}(\vec{d}^m) + \vec{F}^m \circ \left[ \frac{1}{2}L + 2(\vec{\phi}^m \circ D\vec{T}^m) \circ D \right] \end{aligned} 
```

где вектор диагональной поправки $\vec{d}^m$ имеет вид:

```math
\begin{aligned} \vec{d}^m &= \frac{1}{2}\frac{\partial \vec{F}^m}{\partial \vec{T}^m} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \frac{\partial}{\partial \vec{T}^m}(\vec{F}^m \circ \vec{\phi}^m) \circ (D\vec{T}^m \circ D\vec{T}^m) \end{aligned} 
```

"""

# ╔═╡ 296c253c-3fba-4432-b435-358d24af9921
md"""
Несмотря на то, что формулы выглядят немного страшно, если пристально на них смотреть можно заметить, несколько интересных вещей:

1. Матрица ``A^{m+1 | m}``  представляет собой оператор перехода состояния во времени в прямом направлении (он преобразует производные на предыдущем шаге по времени в производные на следующем шаге) для столбцов матрицы чувствительности

2. Матрица ``A`` - трехдиагональна, в самом деле, к единичной матрице мы добавляем диагональную, а потом прибавляем еще диагональную матрицу умноженную на сумму двух трехдиагональных матриц ($L$  и $D$ тоже трехдиагональные) . Почему трехдиагональность важна ? В первую очередь с вычислительной точки зрения. Потому что для трехдиагональных матриц есть быстрые алгоритмы умножения и инвертирования (алгоритм Томаса). Кроме того, это важно с точки зрения скорости работы алгоритмов, так как для хранения трехдиагональной матрицы нужно всего три вектора. 

3. Третий момент является самым важным, выражение для матрицы ``A(\vec{T}^m , \vec{T}^{m+1} )``  не зависит от индекса ``i`` !!!  То есть, матрица перехода (от момента времени  ``m`` к моменту времени ``m+1``) будет одинаковой при дифференцировании по любому из параметров, влияние конкретного параметра добавляется вектором ``\vec{S}_i^m``, в который входят производные от коэффициентов уравнения по параметрам оптимизации. А это значит, что матрица ``A`` будет одинаковой для всех уравнений для столбцов матрицы Якоби.
"""

# ╔═╡ d99bbfe1-d1f7-49d8-ac02-6ff737926854
md"""
Если мы сложим все векторные выражения в матрицы:

```math 
\begin{aligned} \mathcal{J}^m = \left[\matrix {\vec{J}_1^m , \dots , \vec{J}_P^m }\right] 
\\

\mathcal{S}^m = \left[\matrix {\vec{S}_1 , \dots , \vec{S}_P }\right]
\end{aligned} 
```

``\mathcal{J}^m`` - матрица Якоби 

``A^{m+1|m}`` - матрица перехода состояния 

``\mathcal{S}^m`` - матрица влияния коэффциентов
"""

# ╔═╡ 3c86ea0c-d031-4568-871b-8dfc5cec8b25
md"""

```math
 C^m \mathcal{J}^{m+1} = A(\vec{T}^m , \vec{T}^{m+1} )\mathcal{J}^m + \mathcal{S}^m
```

"""

# ╔═╡ a5180e2d-95e5-4955-96ad-dd3e74b1da5c
md"""

```math 
\frac{\partial \vec{F}^m}{\partial \vec{T}^m} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \frac{\partial}{\partial \vec{T}^m}(\vec{F}^m \circ \vec{\phi}^m) \circ (D\vec{T}^m \circ D\vec{T}^m)

```
Еще немного упростим запись, введем векторную функцию :
```math 

\frac{\partial}{\partial \zeta} [\vec{F}^m , \vec{F}^m \circ \vec{\phi}^m] ⋅ [\matrix { L(\vec{T}^m + \vec{T}^{m+1} ) \cr (D\vec{T}^m \circ D\vec{T}^m)}] 


```
```math 
	\zeta = {p , T}
```
"""

# ╔═╡ 5510236f-5d6b-4ae3-88f9-26379ab6295f
md"""

Заметим, что структура слагаемых, возникающих при дифференцировании по температуре $\vec{T}^m$ и по параметрам $\vec{p}$, полностью идентична. Введём универсальный оператор чувствительности коэффициентов по произвольной переменной $\zeta \in \{\vec{T}^m, \vec{p}\}$:

```math
\mathcal{R}(\zeta) = \frac{1}{2}\frac{\partial \vec{F}^m}{\partial \zeta} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \frac{\partial (\vec{F}^m \circ \vec{\phi}^m)}{\partial \zeta} \circ (D\vec{T}^m \circ D\vec{T}^m)
```

Тогда оператор перехода $A^{m+1|m}$ и матрица влияния параметров (чувствительности к параметрам) $\mathcal{S}^m \in \mathbb{R}^{N \times P}$ записываются предельно компактно:

```math
\begin{aligned} A^{m+1\vert{}m} &= I + \mathrm{diag}\!\left(\mathcal{R}(\vec{T}^m)\right) + \vec{F}^m \circ \left[ \frac{1}{2}L + 2(\vec{\phi}^m \circ D\vec{T}^m) \circ D \right]  \end{aligned} 
```
```math 

 \mathcal{S}^m = \mathcal{R}(\vec{p})

```
Объединяя все столбцы чувствительности $\vec{J}_i^m$ в общую матрицу Якоби $\mathcal{J}^m = [\vec{J}_1^m, \dots, \vec{J}_P^m] \in \mathbb{R}^{N \times P}$, получаем матричное уравнение эволюции чувствительности:

```math
C^m \mathcal{J}^{m+1} = A^{m+1\vert{}m} \mathcal{J}^m + \mathcal{S}^m 
```

"""

# ╔═╡ Cell order:
# ╠═0c7bad90-f2f4-11f1-9402-8bd30ee856e5
# ╟─d1f5c029-578a-4f99-b7f4-935939c748b8
# ╟─ffe68d09-313c-4e70-99f4-ab6c288bfd53
# ╟─5b69c36d-7bff-4ab2-b585-b46866ebb6f2
# ╟─6e8323b4-5582-4f75-8eb4-611db0c24484
# ╟─843ddb98-f28a-4b2c-baa1-5725b28d2a28
# ╠═b23406a3-7025-42e1-8141-e7bb2ef4877b
# ╟─4d0d56f2-2012-43cf-ad54-b7da955af49d
# ╟─f290a9fb-053b-4db9-8c50-c95d14af4a5a
# ╟─ee7c6313-16db-453f-80db-6f2af77ab694
# ╟─8d043e4f-d8fd-4abf-a134-3037c4b88f57
# ╟─a662dc78-ec10-433d-b716-bc69c3283538
# ╠═c7507865-c96a-4097-9a54-8a2a6b5d3a74
# ╟─d00bd523-e1be-43a4-aff2-d85da255df15
# ╟─c7a2454d-7b27-4cfb-b025-636017e526f2
# ╟─296c253c-3fba-4432-b435-358d24af9921
# ╠═d99bbfe1-d1f7-49d8-ac02-6ff737926854
# ╟─3c86ea0c-d031-4568-871b-8dfc5cec8b25
# ╠═a5180e2d-95e5-4955-96ad-dd3e74b1da5c
# ╠═5510236f-5d6b-4ae3-88f9-26379ab6295f
