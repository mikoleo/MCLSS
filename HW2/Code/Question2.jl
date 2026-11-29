using LinearAlgebra, SparseArrays, MatrixDepot, PyPlot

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

    errors = zeros(m)
    n = size(b)[1]
    norm_b = norm(b)
    Q = zeros(n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(m+1,m)
    e1 = zeros(m+1)
    e1[1] = 1
    for k=1:m
        w = A*Q[:,k]
        h, beta, worth = hw1_mv_double_gs(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta
        z= (H[:,1:k]\e1 )* norm_b
        x = Q[:,1:k]*z 
        errors[k] = norm(A*x-b)
    end
    

    return errors
end 

function CG(A,b,m)  
    errors = zeros(m)
    x = zeros(size(b))
    r = b 
    p = r
    r_old = dot(r, r)
    for k = 1:m
        Ap = A * p
        alpha = dot(r, r) / dot(p, Ap)
        x = x + alpha* p
        r = r  - alpha * Ap
        R = dot(r, r)
        beta = R/ r_old
        p = r + beta*p
        r_old = R
        errors[k] = norm(A*x-b)
    end
    return errors
end 
    
function CGLS(A,b,m)
    errors = zeros(m)
    X = zeros(size(b,1),m)
    x= zeros(size(b))
    r = b 
    p = r
    r_old = dot(r, r)
    for k = 1:m
        Ap = A * p
        alpha = dot(r, r) / dot(p, Ap)
        x = x + alpha* p
        X[:,k] = x
        r = r  - alpha * Ap
        R = dot(r, r)
        beta = R / r_old
        p = r + beta*p
        r_old =R
        B = A *X[:,1:k] #(n*n) *(n*m) = n*m
        try 
            z = (B'*B) \ (B'*b) 
            errors[k] = norm(B*z-b)
        catch e
            println("Error in iteration ", k, ": ", e)
            return errors, k-1
            break
        end
    end
    return errors, k 
end



n = 100
e = ones(n)
A = -spdiagm(-1 => e[1:n-1], 0 => -6*e, 1 => e[1:n-1])
b = kron(ones(n÷2), [0.0, 1.0]) + ones(n)

m=30
errors_GMRES = GMRES(A,b,m)
errors_CG = CG(A,b,m)
errors_CGLS,k = CGLS(A,b,m)

figure(figsize=(12, 8))
semilogy(1:m, errors_CG, label="Method 1: CG", color="black", linestyle="", marker="*", markersize=8)
semilogy(1:m, errors_GMRES, label="Method 2: GMRES", color="blue", linestyle="", marker="o", markerfacecolor="none", markersize=7)
semilogy(1:k, errors_CGLS[1:k], label="Method 3: CG with LSQ", color="red", linestyle="", marker="+", markersize=8)
yticks([1e-17, 1e-12, 1e-7, 1e-2,1e3],["\$10^{-17}\$", "\$10^{-12}\$", "\$10^{-7}\$", "\$10^{-2}\$", "\$10^{3}\$"])  
ylim([1e-17, 1e3])
xticks([0, 5, 10, 15, 20, 25, 30],["0", "5", "10", "15", "20", "25", "30"])  
xlim([0, 30])
xlabel("Iteration \$p\$")
ylabel("\$||Ax-b||_{2}\$")
legend()
grid()
savefig("../Images/Question2/Q2A.png")



print("Errors at iteration 2: CG = ", errors_CG[2], ", GMRES = ", errors_GMRES[2], ", CGLS = ", errors_CGLS[2])
figure(figsize=(8, 10))
semilogy([2], errors_CG[2], label="Method 1: CG", color="black", linestyle="", marker="*", markersize=8)
semilogy([2], errors_GMRES[2], label="Method 2: GMRES", color="blue", linestyle="", marker="o", markerfacecolor="none", markersize=7)
semilogy([2], errors_CGLS[2], label="Method 3: CG with LSQ", color="red", linestyle="", marker="+", markersize=8)
xlabel("Iteration \$p\$")
ylabel("\$||Ax-b||_{2}\$")
xticks([1.6,1.8, 2, 2.2, 2.4],["1.6", "1.8", "2", "2.2", "2.4"])
xlim([1.6, 2.4])
yticks([0.1528, 0.1529, 0.1530, 0.1531, 0.1532],["0.1528", "0.1529", "0.1530", "0.1531", "0.1532"])
ylim([0.1528, 0.1532])
gca().minorticks_off()
legend()
grid()
savefig("../Images/Question2/Q2A_bis.png")

