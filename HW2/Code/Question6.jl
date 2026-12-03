using LinearAlgebra, PyPlot;
include("./codes_hw__julia_export//pcg_v1.jl")
include("./codes_hw__julia_export//export_heatsink.jl")


function pcg_v2(A, b, m, T1,T2=I; compute_residual=true) 
    TT=promote_type(eltype(b),eltype(A));
    x = zeros(TT, length(b))
    r = copy(b)
    p = T2\(T1 \ r)
    rv = zeros(TT, m)

    for k in 1:m
        rr = dot(r, (T2 \ (T1 \ r)))
        alpha = rr / dot(p, A * p)
        x .+= alpha .* p
        r .-= alpha .* (A * p)
        beta = dot(r, (T2 \ (T1 \ r))) / rr
        p = (T2 \ (T1 \ r)) .+ beta .* p

        if compute_residual
            rv[k] = norm(A * x - b) / norm(b)
        end
    end

    return x, rv
end

#Version for Question 6 -f 
function pcg_v2_2(A, b, m, T1,T2=I) 
    TT=promote_type(eltype(b),eltype(A));
    x = zeros(TT, length(b))
    r = copy(b)
    p = T2\(T1 \ r)
    for k in 1:m
        Ap=A * p
        rr = dot(r, (T2 \ (T1 \ r)))
        alpha = rr / dot(p, Ap)
        x .+= alpha .* p
        r .-= alpha .* (Ap)
        beta = dot(r, (T2 \ (T1 \ r))) / rr
        p = (T2 \ (T1 \ r)) .+ beta .* p
    end
    return norm(A * x - b) / norm(b)
end



function hw1_mv_double_gs(Q,w,k)
    Qk = Q[:,1:k]
    h= Qk'*w
    w = w - Qk*h 
    g = Qk'*w
    w = w -Qk*g
    h = h + g
    beta = norm(w)
    return h, beta, w
end

function GMRES_Precond_2(A,b,m,T1,T2=I)
    b_ori = b
    b = T2 \ (T1 \ b)
    n = size(b)[1]
    norm_b = norm(b)
    Q = zeros(n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(m+1,m)
    e1 = zeros(m+1)
    e1[1] = 1
    for k=1:m
        w = T2 \(T1 \ (A*Q[:,k]))
        h, beta, worth = hw1_mv_double_gs(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta
    end
    z= (H[:,1:m]\e1 )* norm_b
    x = Q[:,1:m]*z 
    return  norm((A * x) - b_ori) / norm(b_ori)

end

function GMRES_Precond(A,b,m,T1,T2=I)
    b_ori = b
    b = T2 \ (T1 \ b)
    n = size(b)[1]
    norm_b = norm(b)
    Q = zeros(n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(m+1,m)
    e1 = zeros(m+1)
    e1[1] = 1
    relative_residual_error=zeros(m)
    for k=1:m
        w = T2 \(T1 \ (A*Q[:,k]))
        h, beta, worth = hw1_mv_double_gs(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta

        z= (H[:,1:k]\e1 )* norm_b
        x = Q[:,1:k]*z 
        relative_residual_error[k] = norm((A * x) - b_ori) / norm(b_ori)
    end
    return relative_residual_error

end


# #B)
for X in 1:2 
    global MODEL = X
    include("./codes_hw__julia_export//heatsink_build_matrices.jl")  
    v = randn(size(A,2)) 
    A* v
    n=50
    time =0
    for i in 1:n
        time+= @elapsed A * v 
    end
    println("Time for A*v (model $MODEL): ", time/n, " seconds")
end 
#²D)
for X in 1:2
    global MODEL = X
    include("./codes_hw__julia_export/heatsink_build_matrices.jl")
    v = rand(size(A, 2))
    A \ v                      
    n = 10
    t_total = 0
    for i in 1:n
        t_total += @elapsed A \ v
    end
    println("Time for A\\v (model $MODEL): ", t_total / n, " seconds")
end

#E)
for X in 1:2
    global MODEL = X
    include("./codes_hw__julia_export/heatsink_build_matrices.jl")
    data = matread("./codes_hw__julia_export/HW__export/heatsink_precond_ref$X.mat")
    T1 = data["T1"]  
    T2 = data["T2"]
    diag_A = diag(A)
    D = Diagonal(diag_A)
    pred =0
    time =0
    n=10
    z = rand(size(A,2))
    norm(T2\(T1\(A*z))-z)/norm(A*z) #compilation
    for i in 1:n
        z = rand(size(A,2))
        time += @elapsed norm(T2\(T1\(A*z))-z)/norm(A*z)
        pred += norm(T2\(T1\(A*z))-z)/norm(A*z)
       
    end
    println("Model $X with preconditioner T1 and T2, average time: ", time/n, " seconds")
    println("Model $X with preconditioner T1 and T2, average error: ", pred/n)
    pred =0
    time =0
    n=10
    z = rand(size(A,2))
    norm(D\(A*z)-z)/norm(A*z) #compilation
    for i in 1:n
        z = rand(size(A,2))
        time += @elapsed norm(D\(A*z)-z)/norm(A*z)
        pred += norm(D\(A*z)-z)/norm(A*z)
    end
    println("Model $X with preconditioner D, average time: ", time/n, " seconds")
    println("Model $X with preconditioner D, average error: ", pred/n)
end
#F_1) 

figure(figsize=(12,8))
for X in 1:1
    global MODEL = X
    include("./codes_hw__julia_export/heatsink_build_matrices.jl")
    data = matread("./codes_hw__julia_export/HW__export/heatsink_precond_ref$X.mat")
    T1 = data["T1"]  
    T2 = data["T2"]
    diag_A = diag(A)
    D = Diagonal(diag_A)
    m=100
    relative_residual_error_M_GMRES = GMRES_Precond(A,rhs,m,T1,T2)
    relative_residual_error_diag_GMRES = GMRES_Precond(A,rhs,m,D)
    relative_residual_error_M_PCG = pcg_v2(A,rhs,m,T1,T2)[2]
    relative_residual_error_diag_PCG = pcg_v2(A,rhs,m,D)[2]


    semilogy(1:m, relative_residual_error_diag_PCG, color="blue",linestyle="--", label="PCG with precond D")
    semilogy(1:m, relative_residual_error_M_PCG, color="green", label="PCG with precond M")

    semilogy(1:m, relative_residual_error_M_GMRES, color="red", label="GMRES with precond M")
    semilogy(1:m, relative_residual_error_diag_GMRES, color="black",linestyle="--", label="GMRES with precond D")

    xticks([0,10,20,30,40,50,60,70,80,90,100],["0","10","20","30","40","50","60","70","80","90","100"])
    xlim([0,100])
    yticks([1e-14, 1e-11, 1e-8, 1e-5, 1e-2 ,1e1],["\$10^{-14}\$","\$10^{-11}\$","\$10^{-8}\$","\$10^{-5}\$","\$10^{-2}\$", "\$10^{1}\$"])
    ylim([1e-14, 1e1])
    legend()
    title("Model $X")
    xlabel("Iteration")
    ylabel("\$||Ax_m-b||/||b||\$")
    grid()
    savefig("./../Images/Question6/Graph_Model_$X.png")
end
# F_2)
println("All for model 1 ")
global MODEL = 1
include("./codes_hw__julia_export/heatsink_build_matrices.jl")
data = matread("./codes_hw__julia_export/HW__export/heatsink_precond_ref1.mat")
T1 = data["T1"]  
T2 = data["T2"]
diag_A = diag(A)
D = Diagonal(diag_A)
m=50
println("Case for m = 50")
tk=zeros(10)
for n =1:10
    t0 = Int(time_ns())
    GMRES_Precond_2(A,rhs,m,T1,T2)
    tk[n] = Int(time_ns())-t0

end 
println("Average time for GMRES with preconditioner M: ", sum(tk)/10, " ns")
println("Error for GMRES with preconditioner M: ", GMRES_Precond_2(A,rhs,m,T1,T2))
tk=zeros(10)
for n =1:10
    t0 =Int(time_ns())
    GMRES_Precond_2(A,rhs,m,D)
    tk[n] = Int(time_ns())-t0
end 
println("Average time for GMRES with preconditioner D: ", sum(tk)/10, "ns")
println("Error for GMRES with preconditioner D: ", GMRES_Precond_2(A,rhs,m,D))
tk=zeros(10)
for n =1:10
    t0 =Int(time_ns())
    pcg_v2_2(A,rhs,m,T1,T2)
    tk[n] = Int(time_ns())-t0
end 
println("Average time for PCG with preconditioner M: ", sum(tk)/10, "ns")
println("Error for PCG with preconditioner M: ", pcg_v2_2(A,rhs,m,T1,T2))
tk=zeros(10)
for n =1:10
    t0 =Int(time_ns())
    pcg_v2_2(A,rhs,m,D)
    tk[n] = Int(time_ns())-t0
end
println("Average time for PCG with preconditioner D: ", sum(tk)/10, "ns")
println("Error for PCG with preconditioner D: ", pcg_v2_2(A,rhs,m,D))


t=Int(time_ns())
A\rhs
tv = Int(time_ns())-t
println("Average time for direct solve: ", tv, "ns  ")
println("Error for direct solve: ", norm(A*(A\rhs)-rhs)/norm(rhs))

m=100

println("Case for m = 100")
tk =zeros(10)
for n =1:10
    t0 =Int(time_ns())
    GMRES_Precond_2(A,rhs,m,T1,T2)
    tk[n] = Int(time_ns())-t0
end
println("Average time for GMRES with preconditioner M: ", sum(tk)/10, " ns")
println("Error for GMRES with preconditioner M: ", GMRES_Precond_2(A,rhs,m,T1,T2))


tk=zeros(10)
for n =1:10
    t0 =Int(time_ns())
    GMRES_Precond_2(A,rhs,m,D)
    tk[n] = Int(time_ns())-t0
end
println("Average time for GMRES with preconditioner D: ", sum(tk)/10, "ns")
println("Error for GMRES with preconditioner D: ", GMRES_Precond_2(A,rhs,m,D))

tk=zeros(10)
for n =1:10
    t0 =Int(time_ns())
    pcg_v2_2(A,rhs,m,T1,T2)
    tk[n] = Int(time_ns())-t0
end
println("Average time for PCG with preconditioner M: ", sum(tk)/10, "ns")
println("Error for PCG with preconditioner M: ", pcg_v2_2(A,rhs,m,T1,T2))
tk=zeros(10)
for n =1:10
    t0 =Int(time_ns())
    pcg_v2_2(A,rhs,m,D)
    tk[n] = Int(time_ns())-t0
end
println("Average time for PCG with preconditioner D: ", sum(tk)/10, "ns")
println("Error for PCG with preconditioner D: ", pcg_v2_2(A,rhs,m,D))


