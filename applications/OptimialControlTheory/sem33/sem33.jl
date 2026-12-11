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

# ╔═╡ 5a623614-23f6-4b54-970e-00f7cf80a8eb
plot_common_args = (grid = true, gridlinewidth=3, gridstyle = :dot,minorgrid=true, box = :on, linewidth = 3);

# ╔═╡ d7f97b34-6fe3-4f47-9d79-b31789040413
html"""
<style>
.plutoui-rangeslider {
		width : 100%;
}
</style>
"""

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
\begin{aligned} A^{m+1 | m} &= I + \mathrm{diag}(\vec{d}^{m+1|m}) + \vec{F}^m \circ \left[ \frac{1}{2}L + 2(\vec{\phi}^m \circ D\vec{T}^m) \circ D \right] \end{aligned} 
```

где вектор диагональной поправки $\vec{d}^m$ имеет вид:

```math
\begin{aligned} \vec{d}^{m+1|m} &= \frac{1}{2}\frac{\partial \vec{F}^m}{\partial \vec{T}^m} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \left[\frac{\partial}{\partial \vec{T}^m}(\vec{F}^m \circ \vec{\phi}^m) \right] \circ (D\vec{T}^m \circ D\vec{T}^m) \end{aligned} 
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
Заметим, что структура слагаемых, возникающих при дифференцировании по температуре $\vec{T}^m$ и по параметрам $\vec{p}$, полностью идентична. Введём универсальный оператор чувствительности коэффициентов по произвольной переменной $\zeta \in \{\vec{T}^m, \vec{p}\}$. Это позволяет еще немного упростить запись, введя векторный оператор :
```math 

\vec{R}^{m+1|m}(\zeta) = \frac{1}{2}\frac{\partial \vec{F}^m}{\partial \zeta} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \frac{\partial (\vec{F}^m \circ \vec{\phi}^m)}{\partial \zeta} \circ (D\vec{T}^m \circ D\vec{T}^m)


```
или как скалярное произведение двух матриц:
```math 


\vec{R}^{m+1|m}(\zeta) = \frac{\partial}{\partial \zeta} [\vec{F}^m , \vec{F}^m \circ \vec{\phi}^m] ⋅ [\matrix { L(\vec{T}^m + \vec{T}^{m+1} ) \cr (D\vec{T}^m \circ D\vec{T}^m)}] 


```
здесь ζ может быть как параметрами оптимизации, так и температурой:
```math 
	\zeta = {p , T}
```
"""

# ╔═╡ 1b702409-f551-45f5-99e3-84b26e72bde3
md"""
Также будем считать, что действие этого оператора на вектор ``\vec{R}(\vec{\xi})``, возвращает матрицу, столбцы которой формируются из векторов оператора  ``\vec{R}``, вызываемого на каждой координате вектора ``\vec{\xi}``, то есть:

```math 

\vec{R}(\vec{\xi}) = [\vec{R}(\xi_1) ,\vec{R}(\xi_2) , \dots , \vec{R}(\xi_P)] , \ \vec{R}(\vec{\xi}) \in \mathcal{R}^{N \times P} , \ \vec{\xi} \in \mathcal{R}^{P \times 1}

```
"""

# ╔═╡ 5510236f-5d6b-4ae3-88f9-26379ab6295f
md"""
Тогда окончательно можно написать итерационное уравнение для вычисления матрицы Якоби  ``\mathcal{J}^{m+1}`` в дискретной форме, полученное методом прямого дифференцирования по параметрам оптимизации  задающим коэффициенты уравнения (теплопроводность, теплоемкость) для схемы Кранка-Николсона. 

```math
C^m \mathcal{J}^{m+1} = A^{m+1\vert{}m} \mathcal{J}^m + \mathcal{S}^m 
```
```math 

 \mathcal{S}^m = \vec{R}^{m+1|m}(\vec{p})

```
```math
\begin{aligned} A^{m+1 | m} &= I + \mathrm{diag}(\vec{R}^{m+1|m}(T)) + \vec{F}^m \circ \left[ \frac{1}{2}L + 2(\vec{\phi}^m \circ D\vec{T}^m) \circ D \right] \end{aligned} 
```

```math 
\vec{R}^{m+1|m}(\zeta) = \frac{1}{2}\frac{\partial \vec{F}^m}{\partial \zeta} \circ L(\vec{T}^m + \vec{T}^{m+1}) + \frac{\partial (\vec{F}^m \circ \vec{\phi}^m)}{\partial \zeta} \circ (D\vec{T}^m \circ D\vec{T}^m)
```
Матрицы имеют следующую размерность:

```math 
\mathcal{J}^m \in \mathbb{R}^{N \times P} , \ \mathcal{S}^m \in \mathbb{R}^{N\times P} , \vec{T} \in \mathbb{R}^{N\times 1} , \ \vec{p} \in \mathbb{R}^{P\times 1}

```
"""

# ╔═╡ 5c8fa70d-8a44-4b4c-bec4-0e6ffc2724e5
md"""

Граничные условия ?

Другие схемы ?

J^m=0 -?

"""

# ╔═╡ 460d17e5-0489-459b-9987-9e95e8f2cf16
const SP = ScaledPolynomials

# ╔═╡ 2713e245-e84c-4577-b503-638d7ed51df0
begin 
	heat_capacity = SP.ScaledPolynomial(SP.BernsteinSymPoly( 2700.0 .*(800.0 , 
															   1000.0 , 1100.0 , 
															 1100.0 , 1100.0)) , xmin = 0.0 , xmax = 1500.0)
	thermal_conductivity = SP.ScaledPolynomial(SP.BernsteinSymPoly( (20.0 , 17.0 , 12.0 , 10.0 , 9.0 , 8.0 , 6.3) ) , xmin = 0.0 , xmax = 1500.0)
	dlam = SP.derivative(thermal_conductivity)
	α_T(t) =thermal_conductivity(t) / heat_capacity(t)
end

# ╔═╡ 373fde7e-5361-4f79-bbf1-8d1cda83cda3
begin 
	t_range = range(0 , 1500 , 1000)
	plot( t_range, 1e-2 * heat_capacity.(t_range) / 2700; plot_common_args... , label  = "Cp ⋅ 10^{-2}")
	plot!( t_range, thermal_conductivity.(t_range); plot_common_args... , label  = "λ")
	plot!( t_range, 1e6*α_T.(t_range); plot_common_args... ,  label  = "α⋅ 10^{6}")
end 

# ╔═╡ a07f76c6-2c9a-4b3b-ad28-183b3f18f907
function CN_step(tk::SVector{P, TS} , λ , C , dλ , T_left::T1, T_right::T2;   Δt = 1e-2 , Δx =                 1e-5) where {P,TS , T1 , T2}
    T = promote_type(TS , T1 , T2)
    
	(F , ϕ) = compute_F_phi(tk , λ , dλ , C , Δt , Δx)
	tk_l = popfirst(F)
	tk_u = pop(F)
    
    zeroT = zero(T)
    oneT = one(T)
    halfT = T(0.5)
    
    d_C  = oneT .+ F
    dl_C = (-halfT) .* tk_l         # F[2:N]
    du_C = (-halfT) .* tk_u        # F[1:N-1]

    #@show typeof(dl_C)
    #@show typeof(d_C)

    d_C  = setindex(d_C,  oneT,  1)
    du_C = setindex(du_C, zeroT, 1)

    d_N  = oneT .- F
    dl_N = halfT .* tk_l
    du_N = halfT .* tk_u
    
    #C_mat = Tridiagonal(dl_C, d_C, du_C) unfortunatel y this doesnt work coz of static vector typing 
    #N = Tridiagonal(dl_N, d_N, du_N)

    C_mat = Tridiagonal(Vector(dl_C), Vector(d_C), Vector(du_C))
    N_mat = Tridiagonal(Vector(dl_N), Vector(d_N), Vector(du_N))


    idx   = SVector{P-2}(2:(P-1))
    b_mid = @. F[idx] * ϕ[idx] * (tk[idx .- 1] - tk[idx .+ 1])^2
    b_vec = vcat(SVector(zeroT), b_mid, SVector(zeroT))

    
    rhs = SVector{P, T}(N_mat * tk + b_vec)

    
    #rhs = N_mat * tk
    rhs = setindex(rhs, T(T_left),  1)
    rhs = setindex(rhs, T(T_right), P)

    return C_mat \ rhs
end

# ╔═╡ 413eeec8-f74d-4f11-b264-bf123de4b884
const IHT = InverseHeatTransfer

# ╔═╡ db934197-c2be-4e5d-9a6f-0943136d16fa
const OHT = IHT.OneDHeatTransfer

# ╔═╡ 6dac63a8-c4bd-4713-b34d-097ea910a35b


# ╔═╡ Cell order:
# ╠═0c7bad90-f2f4-11f1-9402-8bd30ee856e5
# ╠═5a623614-23f6-4b54-970e-00f7cf80a8eb
# ╠═d7f97b34-6fe3-4f47-9d79-b31789040413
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
# ╟─c7507865-c96a-4097-9a54-8a2a6b5d3a74
# ╟─d00bd523-e1be-43a4-aff2-d85da255df15
# ╟─c7a2454d-7b27-4cfb-b025-636017e526f2
# ╟─296c253c-3fba-4432-b435-358d24af9921
# ╟─d99bbfe1-d1f7-49d8-ac02-6ff737926854
# ╟─3c86ea0c-d031-4568-871b-8dfc5cec8b25
# ╟─a5180e2d-95e5-4955-96ad-dd3e74b1da5c
# ╟─1b702409-f551-45f5-99e3-84b26e72bde3
# ╟─5510236f-5d6b-4ae3-88f9-26379ab6295f
# ╠═5c8fa70d-8a44-4b4c-bec4-0e6ffc2724e5
# ╠═460d17e5-0489-459b-9987-9e95e8f2cf16
# ╠═2713e245-e84c-4577-b503-638d7ed51df0
# ╠═373fde7e-5361-4f79-bbf1-8d1cda83cda3
# ╠═a07f76c6-2c9a-4b3b-ad28-183b3f18f907
# ╠═413eeec8-f74d-4f11-b264-bf123de4b884
# ╠═db934197-c2be-4e5d-9a6f-0943136d16fa
# ╠═6dac63a8-c4bd-4713-b34d-097ea910a35b
