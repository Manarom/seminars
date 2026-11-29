### A Pluto.jl notebook ###
# v1.0.3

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

# ╔═╡ c239e2e0-e6a2-11f1-a170-cda53aa43fff
begin 
	topic_folder = abspath(joinpath(@__DIR__ , ".."  ))
	import Pkg
	Pkg.activate(topic_folder)
	using Plots 
	using PlutoUI 
	using OrdinaryDiffEq
	using ScaledPolynomials
	using StaticArrays
	using BenchmarkTools
	using HypertextLiteral
	using InverseHeatTransfer
end

# ╔═╡ de9f88b2-5506-49ed-9bae-93edeccb8da6
using Optimization , OptimizationOptimJL

# ╔═╡ cdea6217-159d-47aa-9a8d-58d5df529b49
BP = ScaledPolynomials.BernsteinSymPoly{3};

# ╔═╡ 1e782f29-79dd-4386-81ae-bdd23f0e84c8
md"""

### Оптимальное управление

Оптимальное управление — это задача поиска такого управляющего воздействия (``\vec{u}(t)`` ), которое переводит систему в нужное состояние (``\vec{x}(t)``) с учётом всех заданных ограничений и при этом минимизирует (или максимизирует) выбранный критерий эффективности.

Классическое оптимальное управление подразумевает наличие  модели системы, которая свзязывает управляющее воздействие и ее состояние. Причем модель полагается детерминированной, то есть она точно и полно описывает динамику системы.

"""

# ╔═╡ bf0693d0-ca05-419c-9f70-e64f81283c53
md"""

Классическое оптимальное управление лежит в основе других направлений, которые позволяют учитывать ошибки либо самой модели, либо по мере управления формируют статистическую модель ошибки модели и внешних шумов.

* **Стохастическое** оптимальное управление: учитывает случайные шумы в системе и погрешности измерений (например, связка линейно-квадратичного регулятора и фильтра Калмана — LQG-управление).

* **Робастное** управление: гарантирует устойчивость и приемлемое качество работы системы даже при наихудших отклонениях параметров модели в заданных пределах.

* **Адаптивное** управление: позволяет регулятору в реальном времени подстраивать свои параметры или уточнять саму модель объекта по мере накопления данных о его реальном поведении.

* **Управление с прогнозирующей моделью (MPC)**: пересчитывает оптимальное управление на каждом шаге с учетом фактического текущего состояния системы, что позволяет компенсировать накопившиеся ошибки моделиро


"""

# ╔═╡ 98756ea0-34a3-4558-886b-1168fc3082c5


@bind drawing @htl("""
<div>
    <canvas id="paint" width="600" height="400" style="border: 1px solid #ccc; cursor: crosshair; background: white;"></canvas>
    <br>
    <button id="clear">Очистить</button>
    <script>
        const div = currentScript.parentElement;
        const canvas = div.querySelector("#paint");
        const ctx = canvas.getContext("2d");
        const clearBtn = div.querySelector("#clear");
        
        let isDrawing = false;
        let strokes = [];
        let currentStroke = [];

        canvas.addEventListener("mousedown", (e) => {
            isDrawing = true;
            currentStroke = [[e.offsetX, e.offsetY]];
            ctx.beginPath();
            ctx.moveTo(e.offsetX, e.offsetY);
        });

        canvas.addEventListener("mousemove", (e) => {
            if (!isDrawing) return;
            currentStroke.push([e.offsetX, e.offsetY]);
            ctx.lineTo(e.offsetX, e.offsetY);
            ctx.stroke();
        });

        window.addEventListener("mouseup", () => {
            if (!isDrawing) return;
            isDrawing = false;
            strokes.push(currentStroke);
            div.value = strokes;
            div.dispatchEvent(new CustomEvent("input"));
        });

        clearBtn.addEventListener("click", () => {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            strokes = [];
            div.value = strokes;
            div.dispatchEvent(new CustomEvent("input"));
        });

        div.value = [];
    </script>
</div>
""")

# ╔═╡ 5294b776-edd7-4ce9-b1af-0457a41a2467
md"""

#### Пример задачи управления 

``x(t)``  - координата 

``\dot{x}(t)`` - скорость движения 

Движением автомобиля мы можем управлять при помощи двух сигналов 

``u(t)`` - ускорение (газ)

``v(t)`` - замедление (торможение)

Уравнение движения: 

``\frac{d}{dt} \dot{x}(t) = u(t) + v(t)`` 				(1)
"""

# ╔═╡ 82528482-867d-488a-9d58-2dd9c5911f5c
md"""

Перепишем уравнение движения в матричной форме:

``\vec{u} = \begin{pmatrix} u(t) \\ v(t) \end{pmatrix}`` - вектор **управляющего воздействия** 


``\vec{x} = \begin{pmatrix} x(t) \\ \dot{x}(t)  \end{pmatrix}`` - вектор **состояния системы** 

"""

# ╔═╡ e40581bf-5a53-412a-a381-d8e5241def9a
md"""
	
Уравнение движения автомобиля можно записать в виде системы обыкновенных дифференциальных уранений :

``\frac{d\vec{x}}{dt} = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix} \vec{x} + 
\begin{pmatrix} 0 & 0 \\ 1 & 1 \end{pmatrix} \vec{u}``

* Мы тут дополнили уравнение (1) тривиальным уравнением: ``\frac{d}{dt}x = \dot{x}(t)``(верхняя строка матричного уравнения выше)

Также будем считать, что мы наблюдаем за объектом на интервале времени:

``t \in [0 , tₛ]``
"""

# ╔═╡ c23faf42-97cf-4ac9-b741-aae1527cfb6e
md""" 

Полная история зависимости ``\vec{x}(t)`` называют траекторией состояния, а ``\vec{v}(t)`` - историей управления или просто управлением

Ну и прежде, чем решать дифур нужны, конечно начальные условия, пусть это будет состояние покоя ``x(0)=0   , \dot{x}(0)=0``
"""

# ╔═╡ 2dd7f9c2-5f7e-4b9e-9a3d-b76c545f1e40
@bind u_params PlutoUI.combine() do Child
	md"""
	Управление (ускорение)
	
	- **u1:** $(Child(Slider(0:0.01:1, default=1.0, show_value=true)))
	- **u2:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	- **u3:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	"""
end

# ╔═╡ c43b5852-3f6a-49a9-92a1-e56f255098da
@bind v_params PlutoUI.combine() do Child
	md"""
	Управление (торможение)
	
	- **v1:** $(Child(Slider(0:0.01:1, default=1.0, show_value=true)))
	- **v2:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	- **v3:** $(Child(Slider(0:0.01:1, default=0.0, show_value=true)))
	"""
end

# ╔═╡ df1250b6-1c30-4f74-b89b-8edba586112e
begin 
	A = SMatrix{2,2}([0.0  1.0; 0.0  0.0])
	B = SMatrix{2,2}([0.0  0.0; 1.0  -1.0])
	f(x, p, t) = begin 
		A,B,V = p
		return A * x + B * V(t)
	end
end

# ╔═╡ 36b406e3-c12c-405c-aae2-8248d3a731a3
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

# ╔═╡ 39934f85-7e47-460e-a1ae-270f3eedb265
md"""

### Целевая функция задачи оптимального контроля 

Общая форма целевой функции задачи оптимального управления :

*``J = h(\vec{x}(t_s) , t_f) + \int_{t_0}^{t_f}{g(\vec{x} , \vec{u}(t) , t)}dt``*

``h``  и ``g`` - это некоторые скалярные функции

Ну и задача оптимального контроля формулируется как :

Найти такое допустимое управляющее воздействие, которое дает допустимую траекторий состояния, которая минимизирует (максимизирует) целевую функцию.  

"""

# ╔═╡ c185e898-aa6a-4827-9d8b-749bf24cfdc5

function f_V(u_params::AbstractVector{T} , v_params::AbstractVector{T} , ::Val{N}= Val(N))  where {T , N}
	poly_type = ScaledPolynomials.BernsteinSymPoly{N}
	u = ScaledPolynomials.ScaledPolynomial(poly_type , [u_params...] , T(0.0) , T(1.0))
	v = ScaledPolynomials.ScaledPolynomial(poly_type , [v_params...] , T(0.0) , T(1.0))
	(t->SVector((u(t) , v(t)))  , u , v)
end

# ╔═╡ cce943ae-0fd0-463e-9d02-9a7ecdffd260
V,u_test , v_test = f_V(SVector(u_params) , SVector(v_params) , Val(3))

# ╔═╡ 15182ca5-25b6-4b5f-823f-3757e7af301c
begin 
	p = (A,B,V)
	x0 = SVector{2}([0.0 , 0.0])
	tspan = (0.0, 1.0)
	prob = ODEProblem(f, x0, tspan ,p)
	sol = solve(prob, Tsit5(), reltol = 1e-3, abstol = 1e-3)
	pl = plot(sol  , title = "Траектория состояния")
end

# ╔═╡ 680c0136-53c3-4290-8b31-302636bd2ec9
begin 
	t_test = range(tspan... , 100)
	p_u_test = plot(;xlabel = "t" )
	plot!(p_u_test , t_test , u_test.(t_test) , label = "Ускорение")
	plot!(p_u_test , t_test , v_test.(t_test), label = "Торможение")
	title!("Управляющее воздействие")
end

# ╔═╡ 3b966111-7f12-44d4-90de-763d111faac2
md"""
	Конечная координата $(@bind(x_end1 ,Slider(1:1e-2:100 , default = 1.0 , show_value = true)))

	
	Конечная скорость $(@bind(x_end2 ,Slider(0.0:1e-2:100, default = 0.0 , show_value = true)))

	"""

# ╔═╡ 82d42bf8-5361-47ee-98c5-00308f48d137
md" Степень полинома для экстраполяции $(@bind N Select(3:10))"

# ╔═╡ 333a44c7-188f-44a6-940c-689113f1246d
function get_u(p)
	(V_cur , u , v) = f_V(p[1:N] , p[(N + 1):end])
	return (V_cur , u , v)
end

# ╔═╡ d1021da7-dcbe-4b18-9d06-f264c0ea866d
function single_ode_solve(p )
	(V_cur , u_poly , v_poly) = get_u(p)
	#f(x, p, t)
	par = (A,B,V_cur)
	x0 = SVector{2}([0.0 , 0.0])
	tspan = (0.0, 1.0)
	prob = ODEProblem(f, x0, tspan ,par)
	sol = solve(prob, Tsit5(), reltol = 1e-3, abstol = 1e-3)
	return (sol, u_poly , v_poly)
end

# ╔═╡ f829c1eb-466a-4e85-b49b-6c9ecc6af5b1
function single_try(p , x_end)
	(sol , _) = single_ode_solve(p)
	return sum((x_end  .- sol[end]).^2)
end

# ╔═╡ b516845e-b438-4279-9d7a-7e6ec5a25ee2
x_end = [ x_end1 , x_end2]

# ╔═╡ 96f42e65-2d04-4006-896a-cf85d49a1196
begin 
	fun  = OptimizationFunction(single_try , AutoForwardDiff())
	starting_p = ones(2 * N)
	starting_p[1] = 0
	lower_b =  zeros(2 * N)
	upper_b  = 1000 * ones(2 * N)
	upper_b[1] = 0.1


	
	probl = OptimizationProblem(fun, starting_p, x_end , lb = lower_b  , ub = upper_b)
	xres = solve(probl , LBFGS())
	dicr_value = single_try(xres , x_end)
	sol_res = single_ode_solve(xres )
	(_ , u_res , v_res) = get_u(xres)
	x_end_opt = sol_res[1][end]
end
	

# ╔═╡ 08015dd9-4e43-44c9-a3d9-c960a8985bd9
md"""
Результат оптимизации:

Координата: $(x_end_opt[1]) \

Скорость: $(x_end_opt[2])
"""

# ╔═╡ b08c7d2c-0a67-4834-bc56-50d5a3ada088
begin 
	plot(sol_res[1])
	title!("Координата/скорость")
end

# ╔═╡ 5ef28230-3763-4866-90c0-8713b1a362f3
begin 
	t_plot= range(0,1,100)
	p_U = plot()
	plot!(p_U , u_res.(t_plot) , label = "Ускорение")
	plot!(p_U , v_res.(t_plot) , label = "Торможение")
	title!(p_U , "Управляющий сигнал")
end

# ╔═╡ 4db45248-93f8-46fa-82f4-52a8ade62a49
begin 

function cost_function(p, x_end, x_start, t_start, t_end)
    V_cur = get_u(p, t_start, t_end) # полиномы на [t_start, t_end]
    prob = ODEProblem(f, x_start, (t_start, t_end), (A, B, V_cur))
    sol = solve(prob, Tsit5(), reltol = 1e-4, abstol = 1e-4)
    
    #  (вес 100)
    terminal_cost = 100.0 * sum((x_end .- sol(t_end)).^2)
    
    # энергия ∫ (u(t)^2 + v(t)^2) dt по сетке из 50 точек
    ts = range(t_start, t_end, length=50)
    energy_cost = sum(sum(abs2, V_cur(t)) for t in ts) * (t_end - t_start) / 50.0
    
    return terminal_cost + 0.1 * energy_cost
end


lb = zeros(6)
ub = ones(6)

end

# ╔═╡ ec016807-1614-4422-88a2-affc05f193b5
md"""

Теперь рассмотрми более приближенную к нашим задачу.

#### Ведение режима нагрева поверхности образца

В качестве основного механизма нагрева у нас используется метод лампового нагрева.  Стандартный способ проведения испытаний на кинетический нагрев  сейчас достаточно простой, нам дан режим ``T_{regime}(t)`` , и у нас есть устройство управления лампами, лампы управляются напряжением ``u(t)`` мы предполагаем , что термопара, заделанная в образец со стороны нагрева показывает нам истинную температуру поверхности. 

Дальше мы берем **П**ропорциональный - **И**нтегрально - **Д**ифференциальный - регулятор  и ведем режим нагрева. 


"""

# ╔═╡ 333953cb-5bef-4d4d-b930-bca92df9d294
md"""

### Линейная модель объекта для дискретного ПИД-регулятора

Чтобы показать, что ПИД-регулятор опирается на линейную модель объекта, опишем систему в пространстве состояний с шагом дискретизации $$Δt_s$$.

#### 1. Состояние системы и заданный режим
* **Физическое состояние системы:** текущая температура, измеряемая термопарой, $$T[k]$$ (и скорость её изменения $$\frac{T[k] - T[k-1]}{Δt_s}$$).
* **Заданный режим нагрева (целевая траектория):** функция времени $$T_{\text{set}}[k]$$, которая входит в **критерий качества** управления — мы хотим минимизировать отклонение $$e[k] = T_{\text{set}}[k] - T[k]$$.

Для формирования интегральной составляющей в вектор состояния $$\mathbf{x}[k]$$ дополнительно включают накопленную ошибку $$I[k] = \sum_{j=0}^{k} \big(T_{\text{set}}[j] - T[j]\big) T_s$$:

$$\mathbf{x}[k] = \begin{pmatrix} T[k] \\ \frac{T[k] - T[k-1]}{T_s} \\ I[k] \end{pmatrix}$$

#### 2. Линейное уравнение динамики
Динамика температуры объекта под действием управляющего сигнала $$u[k]$$ (мощности нагревателя) и известной уставки $$T_{\text{set}}[k]$$ описывается **линейным разностным уравнением**:

$$\mathbf{x}[k+1] = A_d \mathbf{x}[k] + B_d u[k] + E_d T_{\text{set}}[k]$$

где матрицы $$A_d, B_d, E_d$$ состоят из постоянных коэффициентов (определяются теплоемкостью, теплоотдачей и шагом $$T_s$$).

#### 3. Закон управления (ПИД-регулятор)
В рамках линейно-квадратичной задачи (слежение за траекторией $$T_{\text{set}}[k]$$) закон управления формируется как линейная комбинация текущего состояния температуры и целевой траектории. При переходе к стандартным постоянным времени интегрирования $$T_i$$ и дифференцирования $$T_d$$ он принимает вид классического дискретного ПИД-регулятора:

``u[k] = K_p \left( \big(T_{\text{set}}[k] - T[k]\big) + \frac{T_s}{T_i} \sum_{j=0}^{k} \big(T_{\text{set}}[j] - T[j]\big) +\frac{T_d}{T_s} \Big(\big(T_{\text{set}}[k] - T[k]\big) - \big(T_{\text{set}}[k-1] - T[k-1]\big)\Big) \right)``

**Вывод:** сама архитектура ПИД-регулятора предполагает, что связь между мощностью нагревателя $$u[k]$$ и температурой $$T[k]$$ строго линейна (матрицы $$A_d$$ и $$B_d$$ постоянны на всем диапазоне температур).

В теории оптимального управления ПИД-регулятор — это частный случай линейно-квадратичного регулятора (LQR) для простейшей линейной модели объекта без учета ограничений и шумов измерений.
"""


# ╔═╡ 820c619f-ed04-400f-b6f1-9bbc84dccf80
md"""

В действительности, конечно, ПИД регулятор не управляет непосредственно напряжением на лампах, это некоторый сигнал линейно пропроциональный напряжению (например, какой-то нормированный сигнал 4 - 20 мА или это цифровой сигнал для источников тока). Также, в действительности, конечно, силовые блоки не реагируют на управляющий сигнал мгновенно. 

При этом предполагается, что термопара действительно измеряет правильно температуру поверхности. Однако многочисленные эксперименты показывают, что термопара, которая находится непосредственно под излучением ламп показывает температуру не даекватно, проблем может быть несоклько 

"""


# ╔═╡ cfd7434e-1fd4-4b12-ba0d-e0f9a9009119
md"""

При этом обычно в образце есть возможность заделать термопару сверху и снизу.
"""

# ╔═╡ 0a4cce62-b582-477a-b60b-b8e2d0b11232
drawing

# ╔═╡ Cell order:
# ╟─c239e2e0-e6a2-11f1-a170-cda53aa43fff
# ╟─cdea6217-159d-47aa-9a8d-58d5df529b49
# ╟─1e782f29-79dd-4386-81ae-bdd23f0e84c8
# ╟─bf0693d0-ca05-419c-9f70-e64f81283c53
# ╟─98756ea0-34a3-4558-886b-1168fc3082c5
# ╟─5294b776-edd7-4ce9-b1af-0457a41a2467
# ╟─82528482-867d-488a-9d58-2dd9c5911f5c
# ╟─e40581bf-5a53-412a-a381-d8e5241def9a
# ╟─c23faf42-97cf-4ac9-b741-aae1527cfb6e
# ╟─2dd7f9c2-5f7e-4b9e-9a3d-b76c545f1e40
# ╟─c43b5852-3f6a-49a9-92a1-e56f255098da
# ╠═680c0136-53c3-4290-8b31-302636bd2ec9
# ╟─15182ca5-25b6-4b5f-823f-3757e7af301c
# ╠═cce943ae-0fd0-463e-9d02-9a7ecdffd260
# ╟─df1250b6-1c30-4f74-b89b-8edba586112e
# ╟─36b406e3-c12c-405c-aae2-8248d3a731a3
# ╟─39934f85-7e47-460e-a1ae-270f3eedb265
# ╠═de9f88b2-5506-49ed-9bae-93edeccb8da6
# ╠═c185e898-aa6a-4827-9d8b-749bf24cfdc5
# ╠═f829c1eb-466a-4e85-b49b-6c9ecc6af5b1
# ╠═333a44c7-188f-44a6-940c-689113f1246d
# ╠═d1021da7-dcbe-4b18-9d06-f264c0ea866d
# ╟─3b966111-7f12-44d4-90de-763d111faac2
# ╠═82d42bf8-5361-47ee-98c5-00308f48d137
# ╟─b516845e-b438-4279-9d7a-7e6ec5a25ee2
# ╟─08015dd9-4e43-44c9-a3d9-c960a8985bd9
# ╟─b08c7d2c-0a67-4834-bc56-50d5a3ada088
# ╟─5ef28230-3763-4866-90c0-8713b1a362f3
# ╠═96f42e65-2d04-4006-896a-cf85d49a1196
# ╠═4db45248-93f8-46fa-82f4-52a8ade62a49
# ╟─ec016807-1614-4422-88a2-affc05f193b5
# ╠═333953cb-5bef-4d4d-b930-bca92df9d294
# ╠═820c619f-ed04-400f-b6f1-9bbc84dccf80
# ╠═cfd7434e-1fd4-4b12-ba0d-e0f9a9009119
# ╠═0a4cce62-b582-477a-b60b-b8e2d0b11232
