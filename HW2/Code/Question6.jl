using LinearAlgebra;
include("./codes_hw__julia_export//pcg_v1.jl")
include("./codes_hw__julia_export//export_heatsink.jl")


function pcg_v2(A, b, m, T; compute_residual=true) # pas encore changé 
    TT=promote_type(eltype(v),eltype(A));
    x = zeros(TT, length(b))
    r = copy(b)
    p = T \ r
    rv = zeros(TT, m)

    for k in 1:m
        rr = dot(r, T \ r)
        alpha = rr / dot(p, A * p)
        x .+= alpha .* p
        r .-= alpha .* (A * p)
        beta = dot(r, T \ r) / rr
        p = (T \ r) .+ beta .* p

        if compute_residual
            rv[k] = norm(A * x - b) / norm(b)
        end
    end

    return x, rv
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

function GMRES_Precond(A,b,m)# Pas encore changé 
    n = size(b)[1]
    norm_b = norm(b)
    Q = zeros(n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(m+1,m)
    e1 = zeros(m+1)
    e1[1] = 1
    x_star= A\b 
    relative_residual_error=zeros(m)
    relative_error = zeros(m)
    for k=1:m
        w = A*Q[:,k]
        h, beta, worth = hw1_mv_double_gs(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta

        z= (H[:,1:k]\e1 )* norm_b
        x = Q[:,1:k]*z 

        relative_residual_error[k] = norm((A*x)-b)/norm_b
        relative_error[k] = norm(x_star - x)/ norm(x_star)
    end
    return relative_error, relative_residual_error

end


#B)
# for X in 1:2 
#     global MODEL = X
#     include("./codes_hw__julia_export//heatsink_build_matrices.jl")  
#     v = randn(size(A,2)) 
#     A* v
#     n=50
#     time =0
#     for i in 1:n
#         time+= @elapsed A * v 
#     end
#     println("Time for A*v (model $MODEL): ", time/n, " seconds")
# end 
#D)
for X in 1:3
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
for X in 1:3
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
    norm(T2\(T1\(A*z))-z)/norm(A*z) #compilation
    for i in 1:n
        z = rand(size(A,2))
        time += @elapsed norm(T2\(T1\(A*z))-z)/norm(A*z)
        pred += norm(T2\(T1\(A*z))-z)/norm(A*z)
       
    end
    println("Model $X, average time: ", time/n, " seconds")
    println("Model $X, average error: ", pred/n)
    pred =0
    time =0
    n=10
    norm(D\(A*z)-z)/norm(A*z) #compilation
    for i in 1:n
        z = rand(size(A,2))
        time += @elapsed norm(D\(A*z)-z)/norm(A*z)
        pred += norm(D\(A*z)-z)/norm(A*z)
    end
    println("Model $X, average time: ", time/n, " seconds")
    println("Model $X, average error: ", pred/n)
end
#F) 

