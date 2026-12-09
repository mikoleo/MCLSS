using PyPlot

include("schur_parlett.jl")

function questionA()
    A = [1.1 4.1 4; 3 -1 3; -1 4 4]
    f=z->sin(z)
    F=schur_parlett(A,f)
    display(real(F))
end

function questionB(N)
    A = rand(100,100)+1im*rand(100,100)
    A = A/norm(A)
    tv_naif = zeros(N)
    tv_schur = zeros(N)
    
    for i=1:N
        t0_schur = Int(time_ns()) 
        f =z->z^(i)
        F =schur_parlett(A,f)
        tv_schur[i] = (Int(time_ns()) -t0_schur)/1e9
    end
    
    for i in 1:N
        t0_naif = Int(time_ns()) 
        B = copy(A)
        for j=1:i-1
            B=B*A
        end
        tv_naif[i]=(Int(time_ns()) -t0_naif)/1e9
    end
    return tv_naif, tv_schur
end

function plot_questionB(N)
    tv_naive, tv_schur = questionB(N)
    figure(figsize=(12, 8))
    scatter(1:N, tv_schur, color="red",marker="o",label = "schur")
    scatter(1:N, tv_naive, color = "blue", marker= "x", label = "naive")
    xlabel("N")
    ylabel("CPU-time")
    legend()
    grid()
    tight_layout()
    savefig("HW3/Images/Question3/fig_compare_naive_and_schur.png")
end


plot_questionB(200)