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

``C^m\vec{T}^{m+1} = N^m\vec{T}^m + \vec{b}^m``\

``m`` - это индекс момента времени, то есть, вектор ``\vec{T}^m`` - это соответственно распределение температуры по толщине образца в ``m``- й момент времени. Соотвественно данная система уравнений решается итерационно в цикле, стартую с моменты времени ``t_1 = 0.0``, в который распределение температуры по толщине задается начальными условиями. Помимо решения данной системы, также на каждом шаге применяются граничные условия которые меняют первые и последние строки матриц и вектор нелинейной части.


Сами матрицы выражаюстя следующим образом:

``{C}^m = [
\matrix{
1 + F_{1}^m & - \frac{1}{2}F_{1}^m & 0 & \cdots & 0 \cr
-\frac{1}{2}F_{2}^m & 1 + F_{2}^m & -\frac{1}{2}F_{2}^m & \cdots & 0 \cr
0 & -\frac{1}{2}F_{3}^m & 1 + F_{3}^m & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & -\frac{1}{2}F_{N-1}^m \cr
0 & 0 & 0 & -\frac{1}{2}F_{N}^m & 1 + F_{N}^m
}
]``

и

``N^m = [
\matrix{
1 - F_{1}^m & \frac{1}{2}F_{1}^m & 0 & \cdots & 0 \cr
\frac{1}{2}F_{2}^m & 1 - F_{2}^m & \frac{1}{2}F_{2}^m & \cdots & 0 \cr
0 & \frac{1}{2}F_{3}^m & 1 - F_{3}^m & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & \frac{1}{2}F_{N-1}^m \cr
0 & 0 & 0 & \frac{1}{2}F_{N}^m & 1 - F_{N}^m
}
]``

нелинейный член:
``[\vec{b}^m(\vec{T}^m)]_n= F_{n}^m \phi_{n}^m (T^{m}_{n-1} - T^{m}_{n+1})^2``

Который также может быть записан в матричной форме через произведение Адамара (поэлементное умножение матриц)

Существенным образом зависит от параметров оптимизации.

``\vec{b}^m(\vec{T}^m)= \mathrm{diag}(\vec{F}^{m}\circ\vec{\phi}^{m})(D\vec{T}^m\circ D\vec{T}^m)``

``F_{n}^m(\vec{p}) = \frac{a_{n}^m\Delta t}{\Delta x^2}`` - число Фурье, зависит от параметров ``\vec{p}``, задающих свойства материала

``\phi_{n}^m(\vec{p})  = \frac{{\lambda '}_n^m}{4\lambda_n^m}`` - коэффициент нелинейной части

"""

# ╔═╡ 5b69c36d-7bff-4ab2-b585-b46866ebb6f2
md"""
##### Дифференцирование конечно-разностной схемы

Чтобы получить уравнение для столбца матрицы чувствительности ``\vec{J}^m_i= \frac{d \vec{T}^m}{d p_i}`` (далее индекс координаты писать не будем), продифференцируем исходную конечно-разностную схему Кранка-Николсона по параметру ``p``:

``C^m \vec{T}^{m+1} = N^m \vec{T}^m + \vec{b}^m``

Следует обратить внимание, что здесь опять стоит полная производная, то есть, мы должны будем учитывать не только изменение, вызванные изменением параметров системы в явном виде, но и изменения самой температуры за счет этого изменения параметров, то есть, использовать правило цепного дифференцирования.

Chain-rules:

``\frac{df(x(t),y(t))}{dt} = \frac{\partial f}{\partial x} \frac {dx}{dt} + \frac{\partial f}{\partial y} \frac {dy}{dt} ``

Если переменная ``t`` входит в явном виде, то chain-rule дает нам:

``\frac{df(t, x(t))}{dt} = \frac{\partial f}{\partial t} \frac {dt}{dt} + \frac{\partial f}{\partial x} \frac {dx}{dt} =  \frac{\partial f}{\partial t}  + \frac{\partial f}{\partial x} \frac {dx}{dt}``

В непрерывном варианты в результате прямого дифференцирования мы получали систему УЧП из основного уравнения и уравнений для каждой из производных по переменной оптимизации. когда мы дифференцируем проекцию оператора на конечно-разностную сетку, мы ожидаем получичть 
"""

# ╔═╡ 6e8323b4-5582-4f75-8eb4-611db0c24484
md"""


###### 1. Общий вид шага по времени
Применяя правило дифференцирования произведения к обеим частям уравнения, получаем:

``C^m \frac{d\vec{T}^{m+1}}{d p} + \frac{d C^m}{d p} \vec{T}^{m+1} = N^m \frac{ \vec{T}^m}{d p} + \frac{d N^m}{d p} \vec{T}^m + \frac{d \vec{b}^m}{d p}``

Перегруппировав слагаемые относительно искомого вектора ``\vec{J}^{m+1}``, получаем итерационную схему:

``C^m \vec{J}^{m+1} = N^m \vec{J}^m + \left[ \frac{d N^m}{d p} \vec{T}^m - \frac{d C^m}{d p} \vec{T}^{m+1} + \frac{d \vec{b}^m}{d p} \right]``

"""

# ╔═╡ 843ddb98-f28a-4b2c-baa1-5725b28d2a28
md"""

###### 2. Производные матриц системы
Матрицы производных ``\frac{d C^m}{d p}`` и ``\frac{d N^m}{d p}`` сохраняют **трехдиагональную структуру** исходных матриц (а это значит что можно испольовать быстрые алгоритмы), где вместо коэффициентов ``F_n^m`` стоят их производные по параметру. 


Но прежде, чем их дифференцировать удобно переписать их в более компактной форме:

``C = I - \frac{1}{2}diag(\vec{F})L``

``N = I + \frac{1}{2}diag(\vec{F})L``

``diag(\vec{F})`` - операция диагонализации  , ``\vec{F}`` - вектор чисел Фурье для каждой температуры в предыдущий момент времени, далее будем обозначать через произведение Адамара:

``diag(\vec{F})L \equiv \vec{F} ∘ L``

И в матлабе и в джулии произведение векора на матрицу через точку ``a.*A`` дает как раз умножение ``diag(\vec{F})L`` 

``L``  - постоянная матрица:

``L = \matrix{
-2 & 1 & 0 & \cdots & 0 \cr
1 & -2 & 1 & \cdots & 0 \cr
0 & 1 & -2 & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & 1 \cr
0 & 0 & 0 & 1 & -2
}``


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


``\frac{d C^m}{d p} = -\frac{1}{2}\frac{d\vec{F}}{dp} ∘ L``

``\frac{d N^m}{d p} = \frac{1}{2}\frac{d\vec{F}}{dp} ∘ L``

``F_{n}^m(\vec{p}) = \frac{a_{n}^m\Delta t}{\Delta x^2}``

Мы уже считали формулу для  дифференцирования температуропроводности в семинаре по анализу чувствительности (семинар 31)

``\frac{d F_{n}^m}{d p} = \frac{\partial \vec{F}}{\partial p} + \frac{\partial F_n^m}{\partial T} \frac{dT}{dp}``

В векторной записи:

``\frac{d \vec{F}^m}{d p} = \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m``

При дифференцировании только по параметрам теплопроводности :

``\frac{\Delta t}{\Delta x^2} [\frac{1}{C(T)} \frac {\partial \lambda}{\partial  b_i} + \frac  {\lambda'C - C'\lambda}{C^2}\frac{d T}{d b_i} ]``

Подставив в запись получим:

``\frac{d C^m}{d p} = -\frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ L = ``

`` = -\frac{1}{2}\frac{\partial \vec{F}^m }{\partial p} ``


``\frac{d N^m}{d p} = \frac{1}{2}[ \frac{\partial \vec{F}^m }{\partial p} + \frac{\partial \vec{F}^m}{\partial T} ∘ \vec{J}^m] ∘ L``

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

``
C^m \vec{J}^{m+1} = \left[N^m + \frac{1}{2}\mathrm{diag}\!\left(\frac{\partial \vec{F}^m}{\partial \vec{T}^m} \circ L(\vec{T}^m + \vec{T}^{m+1})\right)\right]\vec{J}^m +
``

``
 \frac{1}{2}\left[\frac{\partial \vec{F}^m}{\partial p} \circ L(\vec{T}^m + \vec{T}^{m+1})\right] + \frac{d \vec{b}^m}{d p}
``

"""

# ╔═╡ 8d043e4f-d8fd-4abf-a134-3037c4b88f57
md"""

###### 3. Дифференцирование нелинейного вектора источника
Для компонент вектора ``[\vec{b}^m]_n = F_{n}^m \phi_{n}^m (T^{m}_{n-1} - T^{m}_{n+1})^2`` производная по параметру вычисляется по цепному правилу:

``\frac{d[\vec{b}^m]_n}{d p} = \frac{d F_n^m}{d p} \phi_n^m (T_{n-1}^m - T_{n+1}^m)^2 + ``
``F_n^m\frac{d \phi_n^m}{d p}(T_{n-1}^m - T_{n+1}^m)^2 +  2 F_n^m \phi_n^m (T_{n-1}^m - T_{n+1}^m) \cdot (Z_{n-1}^m - Z_{n+1}^m)``

###### Резюме:

Для решения задачи чувствительности используются **те же матрицы системы** ``C^m`` и ``N^m``, что и для основной температурной задачи. Это позволяет экономить ресурсы и что немаловажно исопльзовать тот же решатель.

"""

# ╔═╡ e7c84b92-1111-44ff-bd67-9308a7704158
md"""

``\begin{bmatrix}
\frac{d F_{1}^m}{d p} & - \frac{1}{2}\frac{d F_{1}^m}{d p} & 0 & \dots \cr
-\frac{1}{2}\frac{d F_{2}^m}{d p} & \frac{d F_{2}^m}{d p} & -\frac{1}{2}\frac{d F_{2}^m}{d p} & \dots \cr
0 & -\frac{1}{2}\frac{d F_{3}^m}{d p} & \frac{d F_{3}^m}{d p} & \dots \cr
\vdots & \vdots & \vdots & \ddots
\end{bmatrix}``

"""

# ╔═╡ Cell order:
# ╠═0c7bad90-f2f4-11f1-9402-8bd30ee856e5
# ╟─d1f5c029-578a-4f99-b7f4-935939c748b8
# ╟─5b69c36d-7bff-4ab2-b585-b46866ebb6f2
# ╠═6e8323b4-5582-4f75-8eb4-611db0c24484
# ╠═843ddb98-f28a-4b2c-baa1-5725b28d2a28
# ╠═b23406a3-7025-42e1-8141-e7bb2ef4877b
# ╠═4d0d56f2-2012-43cf-ad54-b7da955af49d
# ╟─f290a9fb-053b-4db9-8c50-c95d14af4a5a
# ╠═ee7c6313-16db-453f-80db-6f2af77ab694
# ╠═8d043e4f-d8fd-4abf-a134-3037c4b88f57
# ╠═e7c84b92-1111-44ff-bd67-9308a7704158
