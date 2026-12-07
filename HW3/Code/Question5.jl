using LinearAlgebra,PyPlot





function computeExp(epsilon)
    A = [pi 1; 0 pi+epsilon]
    D,V = eigen(A)
    F = Diagonal(exp.(D))
    FJ = V*F*inv(V)

    tau = (exp(epsilon)-1)/epsilon
    I2 = Matrix{Float64}(I,2,2)
    expA = exp(pi)*((1-pi*tau )*I2+tau*A)

    return norm(expA - FJ)/norm(FJ)
end

function plot_comparison()
    epsilons = [10.0^k for k in -10:0.1:1]
    err= [computeExp(epsilon) for epsilon in epsilons]
    figure(figsize=(12, 8))
    loglog(epsilons, err, color="red",marker="o")
    xlabel("epsilon")
    ylabel("||exp(A)-F||")
    grid()
    tight_layout()
    savefig("HW3/Images/Question5/fig_compare_F_and_exp(A).png")
end

plot_comparison()