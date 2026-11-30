using Pkg
Pkg.add("MAT")
using MAT, LinearAlgebra, SparseArrays, PyPlot



vars = matread("HW2/Matlab/cgn_illustration.mat")

A = vars["A"]
b = vars["b"]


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

function GMRES(A,b,m)
    T = promote_type(eltype(A),eltype(b))
    errors = zeros(real(T),m)
    n = size(b)[1]
    norm_b = norm(b)
    Q = zeros(T,n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(T,m+1,m)
    e1 = zeros(T,m+1)
    e1[1] = 1
    tv = zeros(m)
    t0 = Int(time_ns())
    for k=1:m
        w = A*Q[:,k]
        h, beta, worth = hw1_mv_double_gs(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta
        z= (H[:,1:k]\e1 )* norm_b
        x = Q[:,1:k]*z 
        errors[k] = norm(A*x-b)/norm(b)
        tv[k] = Int(time_ns()) -t0
    end
    return errors,tv
end 

function CGN(A,b,m) 
    T = eltype(b)
    errors = zeros(T,m)
    x = zeros(T,size(b))
    r = A' *b 
    s = copy(b)
    p = copy(r)
    r_old = r
    r_prod_old = dot(r,r)
    norm_b = norm(b)
    tv =zeros(m)
    t0 =Int(time_ns())
    for k = 1:m
        q = A*p    
        alpha = r_prod_old / dot(q, q)
        x = x + alpha* p
        s = s -alpha*q
        r = A'*s
        r_prod_new = dot(r,r)
        beta = r_prod_new/ r_prod_old
        p = r + beta*p
        r_old = r 
        r_prod_old = r_prod_new
        errors[k] = norm(A*x-b)/norm_b
        tv[k] = Int(time_ns())-t0
    end
    return errors,tv
end 

m = 80
err_gmres, t_gmres = GMRES(A,b,m)
err_cgn, t_cgn = CGN(A,b,m) 

figure(figsize=(12, 8))
semilogy(1:m, err_gmres, color="blue", linestyle="--", label="GMRES")
semilogy(1:m,err_cgn, color="red", label="CGN")

PyPlot.yticks([1e-18, 1e-11, 1e-4, 1e3],["\$10^{-18}\$", "\$10^{-11}\$", "\$10^{-4}\$", "\$10^{3}\$"])  
ylim([1e-18, 1e3])
PyPlot.xticks([0, 20, 40,60,80],["0", "20", "40", "60", "80"])  
xlim([0, 80])
xlabel("Iteration")
ylabel("||Ax-b||_2")
legend()
PyPlot.grid()  
tight_layout()
PyPlot.savefig("HW2/Images/Question5/fig_iteration_question5.png")

figure(figsize=(12, 8))
semilogy(t_gmres, err_gmres, color="blue", linestyle="--", label="GMRES")
semilogy(t_cgn,err_cgn, color="red", label="CGN")

PyPlot.yticks([1e-18, 1e-12, 1e-6, 1e0],["\$10^{-18}\$", "\$10^{-12}\$", "\$10^{-6}\$", "\$10^{0}\$"])  
ylim([1e-18, 1e0])
PyPlot.xticks([0, 1, 2, 3, 4, 5, 6],["0", "1", "2", "3", "4", "5", "6"])  
xlim([0, 6])
xlabel("CPU-time (seconds)")
ylabel("||Ax-b||_2")
legend()
PyPlot.grid()  
tight_layout()
PyPlot.savefig("HW2/Images/Question5/fig_cputime_question5.png")



# p1 = plot(1:m, err_gmres, yscale = :log10, ls = :dash,color = :blue, label ="GMRES", xlabel = "Iteration", ylabel = "||Ax-b||_2")
# plot!(p1,1:m,err_cgn, color = :red, label ="CGN")

# p2 = plot(t_gmres, err_gmres, yscale=:log10, ls = :dash, color= :blue, label = "GMRES", xlabel ="Iteration", ylabel = "||Ax-b||_2")
# plot!(p2, t_cgn, err_cgn, color = :red, label ="CGN")
# savefig(p1, "HW2/Images/Question5/fig_iteration_question5.png")
# savefig(p2, "HW2/Images/Question5/fig_cputime_question5.png")
# display(plot(p1,p2, size = (1000,400)))