### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ df3387b0-f2d8-11f1-a98a-ed4cd59bff34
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

# ╔═╡ 157d4091-e78d-4097-a81a-fc76b98b3c11
BP = ScaledPolynomials.BernsteinSymPoly{3};

# ╔═╡ 46d7f222-1b75-4d38-aeeb-c7ac832aaa56
CustomPlutoFunctions.drawing_board()

# ╔═╡ 15d631b8-ab02-4618-8219-bb52b74cb8ea
md"""

#### Пример задачи управления 


Начнем с простой задачи, есть автомобиль, который движется вдоль оси, в качестве элементов управления у него есть педаль тормоза и педаль газа, то есть мы можем либо увеличивать, либо уменьшать ускорение движения автомобиля

``x(t)``  - координата 

``\dot{x}(t)`` - скорость движения 

Движением автомобиля мы можем управлять при помощи двух сигналов 

``u(t)`` - ускорение (газ)

``v(t)`` - замедление (торможение)

Уравнение движения: 

``\frac{d}{dt} \dot{x}(t) = u(t) + v(t)`` 				(1)
"""

# ╔═╡ e26884b9-438b-4dc7-9d70-1db5e9020ca6
md"""

Перепишем уравнение движения в матричной форме:

``\vec{u} = \begin{pmatrix} u(t) \\ v(t) \end{pmatrix}`` - вектор **управляющего воздействия** 


``\vec{x} = \begin{pmatrix} x(t) \\ \dot{x}(t)  \end{pmatrix}`` - вектор **состояния системы** 

"""

# ╔═╡ d7374f80-0959-48e7-978a-4f34236eb11b
md"""
	
Уравнение движения автомобиля можно записать в виде системы обыкновенных дифференциальных уранений :

``\frac{d\vec{x}}{dt} = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix} \vec{x} + 
\begin{pmatrix} 0 & 0 \\ 1 & 1 \end{pmatrix} \vec{u}``

* Мы тут дополнили уравнение (1) тривиальным уравнением: ``\frac{d}{dt}x = \dot{x}(t)``(верхняя строка матричного уравнения выше)

Также будем считать, что мы наблюдаем за объектом на интервале времени:

``t \in [0 , tₛ]``
"""

# ╔═╡ 72745199-a7a4-40c5-aa5d-f2f63fa0b08a
md""" 

Полная история зависимости ``\vec{x}(t)`` называют траекторией состояния, а ``\vec{v}(t)`` - историей управления или просто управлением

Ну и прежде, чем решать дифур нужны, конечно начальные условия, пусть это будет состояние покоя ``x(0)=0   , \dot{x}(0)=0``
"""

# ╔═╡ debbc924-a088-4cd6-9484-bcb479223c3d
md"""

### Ограничения

#### Ограничения на параметры состояния системы 

Это те ограничения которые могут быть использованы для формулирования начальных условия ОДУ. Траектория , которая лежит в границах допустимого диапазона называется допустимой траекторией (admissible trajectory)

Например, начальная скорость и координата машины. 

``\vec{x}(t) = \begin{pmatrix}  0 \\  0 \end{pmatrix}``


Кроме того это могут быть ограничения на эволюцию  системы во времени. 

Например, необходимо чтобы машина оказалась в  нужной точке в момент времени ``t_f``, при этом надо, чтобы она имела нулевую сокрость:

``\vec{x}(t_f) = \begin{pmatrix}  L \\  0 \end{pmatrix}``

Условия на вектор состояния также могут быть в виде неравенств:

``\dot{x}(t) ≥ 0``  - требуем, чтобы скорость была больше нуля

#### Ограничения на управляющее воздействие 

Ограничения могут накладываться и на управляющее воздействие, управляющее воздействие , лежащее в границах допустимой области называте допустимым управляющим воздействием (admissible control)

например, так как мы ограничены мощностью двигателя и тормозов, вектор управляющего воздействия  тоже будет ограничен.

``\begin{pmatrix}  0 \\  0 \end{pmatrix} ≤ \vec{u} ≤ \begin{pmatrix}  M_1 \\  M_2 \end{pmatrix}``

"""

# ╔═╡ e295e062-fb67-4a49-b4fe-46dedecd8f91
@bind u_params PlutoUI.combine() do Child
	md"""
	Управление (ускорение)
	
	- **u1:** $(Child(Slider(0:0.01:1, default=1.0, show_value=true)))
	- **u2:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	- **u3:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	"""
end

# ╔═╡ abcb4e20-1dff-4ffb-8f37-1b58045a5b70
@bind v_params PlutoUI.combine() do Child
	md"""
	Управление (торможение)
	
	- **v1:** $(Child(Slider(0:0.01:1, default=1.0, show_value=true)))
	- **v2:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	- **v3:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	"""
end

# ╔═╡ 5f2d0938-2387-4127-9d4b-94720475975d
begin 
	A = SMatrix{2,2}([0.0  1.0; 
					  0.0  0.0])
	
	B = SMatrix{2,2}([0.0  0.0; 
					  1.0  -1.0])
end

# ╔═╡ d5ed7131-68b8-49e0-95f3-9815abecbe49
begin 
	function state_equation(;A=A , B=B)
			f(x, u, t) = begin 
				return A * x + B * u(t)
			end
		return f
	end
end

# ╔═╡ f218adde-2ffa-47b2-b10e-fbd5341edbcd
md"""

Функция берет параметры уппроксимации ускорения и торможения, создает полиномы Бернштейна и возхвращает (мвекторную функцию от времени , ускорение, торможение)

"""

# ╔═╡ 6f243a16-6681-4850-aec2-37058a8198cb
function f_V(u_params::AbstractVector{T} , v_params::AbstractVector{T} , ::Val{N}= 						Val(N))  where {T , N}
	poly_type = ScaledPolynomials.BernsteinSymPoly{N}
	u = ScaledPolynomials.ScaledPolynomial(poly_type , [u_params...] , T(0.0) , T(1.0))
	v = ScaledPolynomials.ScaledPolynomial(poly_type , [v_params...] , T(0.0) , T(1.0))
	(t->SVector((u(t) , v(t)))  , u , v)
end

# ╔═╡ 10b6df97-405b-40b6-b50d-4287586c28d6
V,u_test , v_test = f_V(SVector(u_params) , SVector(v_params) , Val(3))

# ╔═╡ ee24ab39-37e4-43ff-a750-0fb328fbf7bc
begin 
	tspan = (0.0, 1.0)
	f = state_equation()
	prob = ODEProblem(f, SVector{2}([0.0 , 0.0]), tspan , V)
	sol = solve(prob, Tsit5(), reltol = 1e-3, abstol = 1e-3)
	pl = plot(sol  , title = "Траектория состояния")
end

# ╔═╡ 8211eb13-2550-49ba-9554-2d9f8e5c3808
begin 
	t_test = range(tspan... , 100)
	p_u_test = plot(;xlabel = "t" )
	plot!(p_u_test , t_test , u_test.(t_test) , label = "Ускорение")
	plot!(p_u_test , t_test , v_test.(t_test), label = "Торможение")
	title!("Управляющее воздействие")
end

# ╔═╡ b554f8fc-b032-4dd4-a3d8-11b56dec12b7
md"""

Решает диффур с набором параметров и возвращает невязку между решением и заданием x_end

"""

# ╔═╡ f180c0ab-a710-46db-a9f0-0067c078733a
md" Формируем функцию для расчета управляющего воздействия из единого вектора параметров"

# ╔═╡ a9528e80-dc23-4a10-9657-4ec21b486724
md"""
Стартовая координата $(@bind(x01 ,Slider(1:1e-2:100 , default = 1.0 , show_value = true)))


Стартовая скорость $(@bind(x02 ,Slider(0.0:1e-2:100, default = 0.0 , show_value = true)))
"""

# ╔═╡ 8260e02b-1fcd-4971-b6d4-e0c46a2e5788
md"""
	Конечная координата $(@bind(x_end1 ,Slider(1:1e-2:100 , default = 1.0 , show_value = true)))

	
	Конечная скорость $(@bind(x_end2 ,Slider(0.0:1e-2:100, default = 0.0 , show_value = true)))

	"""

# ╔═╡ 4b0e7ded-9b00-4bb3-94e6-ee454b0029bc
md" Степень полинома для экстраполяции $(@bind N Select(3:10))"

# ╔═╡ bda8302f-84a0-41b8-b749-e04d1cd51f54
function get_u(p)
	(V_cur , u , v) = f_V(p[1:N] , p[(N + 1):end] , Val(N))
	return (V_cur , u , v)
end

# ╔═╡ 3d67a2b3-d4f2-4fed-9277-68e4bc234560
function single_ode_solve(p  ; fun=f , tstart=0.0 , tend=1.0 , x0 = SVector{2}([0.0 					, 0.0]))
	(V_cur , u_poly , v_poly) = get_u(p)
	tspan = (tstart, tend)
	prob = ODEProblem(fun, x0, tspan , V_cur)
	sol = solve(prob, Tsit5(), reltol = 1e-3, abstol = 1e-3)
	return (sol, u_poly , v_poly)
end

# ╔═╡ 6cb59492-8413-4a06-858f-636b62a60e0c
function  single_try(;fun = f , tstart=0.0 , tend = 1.0 , x0 = SVector{2}((0.0 , 0.0)))
		return function single_try_wrapped(p , x_end)
					(sol , _) = single_ode_solve(p ;fun = fun , tstart = tstart , tend = tend , x0=x0)
					return sum((x_end  .- sol[end]).^2) + 1e-4 * sum(p.^2)
				end
end

# ╔═╡ 7e11dd1e-a60b-4cd2-8ad6-7a8d0cb009c3
x_end = [ x_end1 , x_end2]

# ╔═╡ f0061cae-620a-4a49-a3fb-7e67ffc69012
md"""
Сопротивление воздуха 
$(@bind γ Slider(0:1e-2:10 , default = 0.0 , show_value = true) )
"""

# ╔═╡ 38eb28a4-4020-45d6-bac5-f5873454236b
	A_mod = SMatrix{2,2}([0.0  1.0; 
					  		0.0  -γ]);

# ╔═╡ 26940bfa-473c-4a82-8e26-b4ac372f41f3
function single_controller_loop(x0 , x_end ; A=A  , starting_p=nothing , 				optimfun = nothing , tstart = 0 , tend = 1.0) 
	if isnothing(optimfun)
		fff = single_try(fun = state_equation(A=A), 
						 tstart = tstart , 
						 tend = tend , 
						 x0 = x0)
		
		optimfun  = OptimizationFunction(fff , AutoForwardDiff())
	end
	if isnothing(starting_p)
		starting_p = ones(2 * N)
		starting_p[1] = 0
	end
	lower_b =  zeros(2 * N)
	upper_b  = 1000 * ones(2 * N)
	upper_b[1] = 0.1


	
	probl = OptimizationProblem(optimfun, starting_p, x_end , 
								lb = lower_b  ,
								ub = 	upper_b)
	
	xres = solve(probl , LBFGS())
	dicr_value = fff(xres , x_end)
	sol_res = single_ode_solve(xres   , fun = state_equation(A=A) , x0 = x0)
	(_ , u_res , v_res) = get_u(xres)
	x_end_opt = sol_res[1][end]
	return (sol_res , u_res , v_res , x_end_opt)
end

# ╔═╡ 3558696c-e684-48dd-a5db-c9f693564f98
begin 
	x0 = SVector((x01 , x02))
	(sol_res , u_res , v_res , x_end_opt) = single_controller_loop(x0 , x_end , A = A_mod)
end

# ╔═╡ f31fd8cf-8ad3-4dbd-af74-33a8c11c5c0e
md"""
Результат оптимизации:

Координата: $(x_end_opt[1]) \

Скорость: $(x_end_opt[2])
"""

# ╔═╡ 1b1ac939-04fe-4b0f-ab7f-49ee0d6bcb54
begin 
	plot(sol_res[1])
	scatter!([1.0 ] , [x_end[1]] , markercolor = :blue ,label = "Задание координата")
	scatter!([1.0 ] , [x_end[2]] , markercolor = :red , label = "Задание скорость")
	xlims!(0.0 , 1.1)
	title!("Координата/скорость")
end

# ╔═╡ 5291d301-c7c3-4405-a587-09c4ea14c3a2
begin 
	t_plot= range(0,1,100)
	p_U = plot()
	plot!(p_U , u_res.(t_plot) , label = "Ускорение")
	plot!(p_U , v_res.(t_plot) , label = "Торможение")
	title!(p_U , "Управляющий сигнал")
end

# ╔═╡ b5f63325-b8cb-49d0-ad93-f5bc1a34fe13
@bind trajectory_regime CustomPlutoFunctions.multi_values_table(Slider , (:t1 , :t2 , :t3 , :t4 , :t5 , :t6) , default_values = ntuple(6) do i
		range(0,200,2001)
end,
defaults= (20.0 , 40.0 , 90.0 , 90.0 , 120.0 , 120.0) , show_value = true
)

# ╔═╡ b7a72224-22dc-41b3-af95-35ccb77ce315
begin
	x_regime = [trajectory_regime...]
	t_regime = collect(range(1 , 6.0 , 6))
	plot(t_regime , x_regime , marker = :circle)
end

# ╔═╡ a5cc64bc-5ce9-4ebf-8787-013b19b9adfc
begin 
    for (t , x_end) in zip(t_regime , x_regime)
    end
end

# ╔═╡ badc0afa-b0aa-4ecd-9a7a-92ad720a1953
md"""

#### Пример формулировки уравнения состояния для одномерного нелинейного уравнения теплопроводности (уравнения в частных производных) для задачи II

Одномерное уравнение теплопроводности


``
\begin{cases} \matrix{
\frac {1}{a(T)} \frac{\partial T}{\partial t}  =\frac{\partial^2 T}{\partial x^2} +   \frac{\lambda'(T)}{\lambda(T)} (\frac{\partial T}{\partial x})^2 \cr 
T(x,0) = \phi(x),x   \in [0,b] *\cr
T(b,t) = f(t), t \in [0,t_m] **\cr
-\lambda(T(b,t))\frac{\partial T}{\partial x} (b,t) = \tilde {q}(t) ***
} \end{cases}
``

`*` - начальные условия , 
`**` - граничные условия первого рода , 
`***` - граничные условия второго рода , 
  ``a(T) =\frac {\lambda(T)}{c_p(T)\rho}`` - коэффициент температуропроводности, а ``\lambda'(T)=\frac {d\lambda}{dT}``. Правая часть данного уравнения содержит линейный дифференциальный оператор и  нелинейную часть. 

"""

# ╔═╡ f8a7013f-88ca-4ab8-a8e3-2c0f210087c4
md"""

Возникает вопрос, а где здесь вектор управления ? 

Если смотреть на нагреваемый слой материала как на черный ящик, то у него в одномерном случае есть только два канала взаимодействия с внешним миром - через граничные условия сверху и снизу (также можно управлять внутренними источниками, что происходит, например, при индукционном нагреве),  в случае одностороннего нагрева лампам управляющее воздействие  - через верхнюю границу. Таким образом управляющий сигнал (предположим, что мы управляем непосредственно напряжением на лампах) будет встроен в граничные условия сверху:


``-\lambda(T)\frac{\partial T}{\partial x} (0,t) =\tilde{q}`` - граничные условия Неймана

``\tilde{q} = Ku^2 -ϵ(T)σ(T^4 - T_{ref}^4) - h(T)(T - T_{sur})``

Первый член - излучение, второй - конвекция, третий - падающее излучение, ``\epsilon`` - излучательная способность, ``σ`` - постоянная Стефана, ``h`` - коэффициент теплоотдачи, ``K`` - коэффициент пропорциональности между тепловым потоком и мощностью ламп.

"""

# ╔═╡ 4abc3b50-687d-484a-87c3-a2aacea46df1
md"""

As an example of more complicated differentiation lets calculate the jacobian of finite difference Crank-Nicolson scheme step for temperature dependent physical properties 

Stencile has the following form:

``-\frac{1}{2}F_n^kT^{k+1}_{n+1} + T^{k+1}_n (1 + F_n^m ) -\frac{1}{2} F_n^kT^{k+1}_{n-1} =\frac{1}{2}F_n^k T^{k}_{n+1} +  T^{k}_n(1 -  F_n^k) + \frac{1}{2}F_n^kT^{k}_{n-1}+`` 

``+F_{n}^k \phi_{n}^k (T^{k}_{n-1} - T^{k}_{n+1})^2``

``F_n^k =\frac{ \alpha_n^k\Delta t }{\Delta x^2}`` - Fourier number,  ``\alpha_n^k `` - thermal diffusivity

``\phi_n^k = \frac{(\frac{d\lambda}{dT})_n^k}{4\lambda_n^k}`` - nonlinear part

In matrix form

``C^{k}\vec{T}^{k+1} = N^k\vec{T}^k + \vec{b}^k``


``{C}^k = [
\matrix{
1 + F_{1}^k & - \frac{1}{2}F_{1}^k & 0 & \cdots & 0 \cr
-\frac{1}{2}F_{2}^k & 1 + F_{2}^k & -\frac{1}{2}F_{2}^k & \cdots & 0 \cr
0 & -\frac{1}{2}F_{3}^k & 1 + F_{3}^k & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & -\frac{1}{2}F_{N-1}^k \cr
0 & 0 & 0 & -\frac{1}{2}F_{N}^k & 1 + F_{N}^k
}
]``

and

``N^k = [
\matrix{
1 - F_{1}^k & \frac{1}{2}F_{1}^k & 0 & \cdots & 0 \cr
\frac{1}{2}F_{2}^k & 1 - F_{2}^k & \frac{1}{2}F_{2}^k & \cdots & 0 \cr
0 & \frac{1}{2}F_{3}^k & 1 - F_{3}^k & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & \frac{1}{2}F_{N-1}^k \cr
0 & 0 & 0 & \frac{1}{2}F_{N}^k & 1 - F_{N}^k
}
]
``

"""

# ╔═╡ 28bd59c6-5327-43a7-a8be-69211f469369
md"""
Граничные условия Неймана (вывод в семинаре 27)

 ``(1 +  F_1^k)  T^{k+1}_1 - F_1^kT^{k+1}_{2} = (1 -  F_1^k) T^{k}_1 + F_1^k T^{k}_{2}  + 4 F_1^k \phi_1^k (\Delta x \frac{q^{k}}{\lambda_1^k})^2``

``+ F_1^k  \frac{\Delta x}{\lambda_1^k} (q^{k} + q^{k + 1})``

Соответсвенно они меняют первые строки матриц:

``C_1^k = [\matrix{1 + F_{1}^k & - F_{1}^k & 0 & \cdots & 0 }]``

``N_1^k = [\matrix{1 - F_{1}^k &  F_{1}^k & 0 & \cdots & 0 }]``

Для нелинейного члена общий вид был таким:

``[\vec{b}^k(\vec{T}^k)]_n= F_{n}^k \phi_{n}^k (T^{k}_{n-1} - T^{k}_{n+1})^2``

Первый элемент этого вектора теперь будет таким :

``[\vec{b}^k(\vec{T}^k)]_1 = F_1^k T^{k}_{2}  + 4 F_1^k \phi_1^k (\Delta x \frac{q^{k}}{\lambda_1^k})^2 + F_1^k  \frac{\Delta x}{\lambda_1^k} (q^{k} + q^{k + 1})``

Напомню, что тепловой поток у нас это та величина, в которую входит управляющее воздействие:

``\tilde{q} = -ϵ(T)σ(T^4 - T_{ref}^4) - h(T)(T - T_{sur}) + Ku^2``

И тут возникает проблема, уравнение состояния у нас формулируется в виде:

``\vec{x}_{k + 1}= \vec{a}_{d}(\vec{x}_k , \vec{u}_k , k)``

То есть, и управляющее воздействие,  и вектор состояния ``\vec{u}_k`` должны стоять справа и быть в **текущий** момент времени ``k``, ведь мы хотим предсказать будущее (``k+1``) - й момент времени,  а у нас в граничном условии , помимо ``q^k`` присутствует и ``q^{k+1}``. 

Когда мы просто решаем диффур, граничные условия нам известны, они входят в постановку задачи, поэтому мы просто берем тепловой поток для следущего момента времени и все. Но в ОУ так сделать нельзя, так как управляющее воздействие является причиной, мы его не знаем наперед во времени.

Вторая проблема это то, что зависимость теплового потока в следующий момент времени от ``T_{k+1}`` нелинейна , поэтому, мы не можем привести уравнение к виду, когда слева у нас стоит вектор состояния в следующий момент, а справа - в текущий

``q^{k+1} = -ϵ(T_{k+1})σ(T_{k+1}^4 - T_{ref}^4) + h(T_{k+1})(T_{k+1} - T_{sur}) + Ku^2``

Первая проблема решается игнорированием, предполагается, что на протяжении всего интервала прогнозирования управляющее напряжение остается постоянным, то есть:

``q^{k+1}(T^{k+1} , u_k)``

Вторая проблема в текущей постановке состоит в нелинейной зависимости ``q^{k+1}`` от ``T_{k+1}``, что мешает перенести все связанное с будущим вправо.

Эта проблема решается линеаризацией:

``F(x_{k+1}) =F(x_{k}) + \frac{dF}{dT}(x_k)*(x_{k+1} - x_k)``

Радиационный член соотвественно будет:

``ϵ(T_{k+1})σ(T_{k+1}^4 - T_{ref}^4) =σ [ \frac{dϵ(T_{k})}{dT}⋅(T_{k}^4 - T_{ref}^4) +  ϵ(T_{k})⋅4T_{k}^3]⋅(T_{k+1} - T_{ref})``

Соответственно, теперь можно перенести `T_{k+1}` в левую часть конечно разностного уравнения, это добавит некоторую добавку к первому элементу матрицы ``С``

``C_1^k = [\matrix{1 + F_{1}^k + \frac{dϵ(T_{k})}{dT}⋅(T_{k}^4 - T_{ref}^4) +  ϵ(T_{k})⋅4T_{k}^3], & - F_{1}^k, & 0, & \cdots & 0 }]``
"""

# ╔═╡ Cell order:
# ╠═df3387b0-f2d8-11f1-a98a-ed4cd59bff34
# ╠═157d4091-e78d-4097-a81a-fc76b98b3c11
# ╠═46d7f222-1b75-4d38-aeeb-c7ac832aaa56
# ╟─15d631b8-ab02-4618-8219-bb52b74cb8ea
# ╟─e26884b9-438b-4dc7-9d70-1db5e9020ca6
# ╟─d7374f80-0959-48e7-978a-4f34236eb11b
# ╟─72745199-a7a4-40c5-aa5d-f2f63fa0b08a
# ╟─debbc924-a088-4cd6-9484-bcb479223c3d
# ╟─e295e062-fb67-4a49-b4fe-46dedecd8f91
# ╟─abcb4e20-1dff-4ffb-8f37-1b58045a5b70
# ╠═8211eb13-2550-49ba-9554-2d9f8e5c3808
# ╠═ee24ab39-37e4-43ff-a750-0fb328fbf7bc
# ╠═10b6df97-405b-40b6-b50d-4287586c28d6
# ╠═5f2d0938-2387-4127-9d4b-94720475975d
# ╠═38eb28a4-4020-45d6-bac5-f5873454236b
# ╠═d5ed7131-68b8-49e0-95f3-9815abecbe49
# ╠═f218adde-2ffa-47b2-b10e-fbd5341edbcd
# ╠═6f243a16-6681-4850-aec2-37058a8198cb
# ╠═b554f8fc-b032-4dd4-a3d8-11b56dec12b7
# ╠═6cb59492-8413-4a06-858f-636b62a60e0c
# ╠═f180c0ab-a710-46db-a9f0-0067c078733a
# ╠═bda8302f-84a0-41b8-b749-e04d1cd51f54
# ╠═3d67a2b3-d4f2-4fed-9277-68e4bc234560
# ╠═a9528e80-dc23-4a10-9657-4ec21b486724
# ╠═8260e02b-1fcd-4971-b6d4-e0c46a2e5788
# ╠═4b0e7ded-9b00-4bb3-94e6-ee454b0029bc
# ╠═7e11dd1e-a60b-4cd2-8ad6-7a8d0cb009c3
# ╠═f31fd8cf-8ad3-4dbd-af74-33a8c11c5c0e
# ╠═f0061cae-620a-4a49-a3fb-7e67ffc69012
# ╠═1b1ac939-04fe-4b0f-ab7f-49ee0d6bcb54
# ╠═5291d301-c7c3-4405-a587-09c4ea14c3a2
# ╠═26940bfa-473c-4a82-8e26-b4ac372f41f3
# ╠═3558696c-e684-48dd-a5db-c9f693564f98
# ╠═b5f63325-b8cb-49d0-ad93-f5bc1a34fe13
# ╠═b7a72224-22dc-41b3-af95-35ccb77ce315
# ╠═a5cc64bc-5ce9-4ebf-8787-013b19b9adfc
# ╟─badc0afa-b0aa-4ecd-9a7a-92ad720a1953
# ╟─f8a7013f-88ca-4ab8-a8e3-2c0f210087c4
# ╟─4abc3b50-687d-484a-87c3-a2aacea46df1
# ╠═28bd59c6-5327-43a7-a8be-69211f469369
