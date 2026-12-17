using LinearAlgebra, PyPlot



function find_two_closest_eigenvalue(A,mu)
    ev = eigvals(Symmetric(A))
    idx = sortperm(abs.(ev .- mu))      
    return ev[idx[1]], ev[idx[2]]
end


function power_method(A,v)
    n = 50
    ev= eigvals(Symmetric(A))
    lambda_1 =ev[end]
    lambda_2 = ev[end-1]
    err = zeros(n)
    rate_list = zeros(n)

    rate = lambda_2/lambda_1
    lambda =0.0
    endlist_err= 0

    #Power method
    for k in 1:n
        w = A*v
        v = w/norm(w)
        lambda = v'*A*v
        error = abs(lambda - lambda_1)
        if error < 1e-16
            endlist_err = k -1
            break
        end
        err[k] = error
    end 
    endlist_rate= 0
    #rate list 
    for k in 1:n
        theoretical_error = rate^(2*k)
        if theoretical_error < 1e-16
            endlist_rate = k-1
            break
        end
        rate_list[k] = theoretical_error
    end
    if endlist_rate == 0
        endlist_rate = n
    end
    if endlist_err == 0 
        endlist_err = n
    end
    return err[1:endlist_err],endlist_err,rate_list[1:endlist_rate],endlist_rate
end


function inverse_iteration(A,v,mu)
    n=50
    lambda_2, lambda_3 = find_two_closest_eigenvalue(A,mu)
    lambda = 0.0
    err = zeros(n)
    rate_list = zeros(n)
    rate = abs((lambda_2 - mu)/abs(lambda_3 - mu))

    w=similar(v)
    v = v/norm(v) 

    endlist_err= 0
    for k in 1:n
         w = inv((A - mu*I))*v
        v = w/norm(w)
        lambda = v'*A*v
        error= abs(lambda - lambda_2)
        if error < 1e-16
            endlist_err = k -1
            break
        end
        err[k] = error
    end
    endlist_rate= 0
    for k in 1:n
        theoretical_error = rate^(2*k)
        if theoretical_error < 1e-16
            endlist_rate = k-1
            break
        end
        rate_list[k] = theoretical_error
    end
    if endlist_rate == 0
        endlist_rate = n
    end
    if endlist_err == 0
        endlist_err = n
    end
    return err[1:endlist_err],endlist_err,rate_list[1:endlist_rate],endlist_rate
end


function rayleigh_quotient_iteration(A,v,n)
    v = v/norm(v)
    lambda = v'*A*v                 
    lambdas = zeros(n)

    for k in 1:n
        w = inv((A - lambda*I))*v    
        v = w/norm(w)
        lambda = v'*A*v
        lambdas[k] = lambda
    end
    ev = eigvals(A)                
    lambda_star = ev[argmin(abs.(ev .- lambdas[end]))]
    err = abs.(lambdas .- lambda_star)
    return err
end



# Main

A = [4.0 1.0 1.0; 1.0 3.0 0.0; 1.0 0.0 2.0]
v = [1.0, 1.0, 1.0]
mu = 3.0


figure(figsize=(15, 8))
subplot(1, 2, 1)
err, end_err, theory, endlist_theory = power_method(A, v)
semilogy(1:end_err, err, marker="o", color="blue", label="Observed ")
semilogy(1:endlist_theory, theory, linestyle="--", color="red", label="Theory")
ylim([1e-16, 1])
yticks([1e-16,1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1],["\$10^{-16}\$", "\$10^{-14}\$", "\$10^{-12}\$", "\$10^{-10}\$", "\$10^{-8}\$", "\$10^{-6}\$", "\$10^{-4}\$", "\$10^{-2}\$", "\$10^{0}\$"])
legend()
grid()
xlabel("Iteration")
ylabel("Error")
title("Power Method")

subplot(1, 2, 2)
err, end_err, theory, endlist_theory= inverse_iteration(A, v, mu)
semilogy(1:end_err, err, marker="o", color="blue", label="Observed ")
semilogy(1:endlist_theory, theory, linestyle="--", color="red", label="Theory")
ylim([1e-16, 1])
yticks([1e-16,1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1],["\$10^{-16}\$", "\$10^{-14}\$", "\$10^{-12}\$", "\$10^{-10}\$", "\$10^{-8}\$", "\$10^{-6}\$", "\$10^{-4}\$", "\$10^{-2}\$", "\$10^{0}\$"])
legend()
grid()
xlabel("Iteration")
ylabel("Error")
title("Inverse Iteration")

savefig("../Images/Question1_A&B.png")




figure(figsize=(15, 8))
subplot(1, 2, 1)
err= rayleigh_quotient_iteration(A,v,6)
semilogy(1:6, err, marker="o", color="blue", label="Observed ")
ylim([1e-17, 1])
yticks([1e-17,1e-12, 1e-8, 1e-4, 1],["\$10^{-17}\$", "\$10^{-12}\$", "\$10^{-8}\$", "\$10^{-4}\$", "\$10^{0}\$"])
legend()
grid()
xlabel("Iteration")
ylabel("Error")
title("Rayleigh Quotient Iteration")
subplot(1, 2, 2)

A = [4.0 1.0 1.0; 1.5 3.0 0.0; 1.0 0.0 2.0]
err= rayleigh_quotient_iteration(A,v,7)
semilogy(1:7, err, marker="o", color="blue", label="Observed ")
ylim([1e-17, 1])
yticks([1e-17,1e-12, 1e-8, 1e-4, 1],["\$10^{-17}\$", "\$10^{-12}\$", "\$10^{-8}\$", "\$10^{-4}\$", "\$10^{0}\$"])
legend()    
grid()
xlabel("Iteration")
ylabel("Error")
title("Rayleigh Quotient Iteration Perturbed matrix")
savefig("../Images/Question1_C&D.png")
