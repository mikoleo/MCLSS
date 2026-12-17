using MAT
using LinearAlgebra
using Statistics
using PyPlot

function hw1_gs_mv_single(Q,w,k)
    Qk = Q[:,1:k]
    h= Qk'*w
    w = w - Qk*h 
    beta = norm(w)
    return h, beta, w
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

function arnoldi_method_2(A,b,m)
    n = size(b)[1]
    Q = zeros(Complex,n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(Complex,m+1,m)
    for k=1:m
        w = A*Q[:,k]
        h, beta, worth = hw1_mv_double_gs(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta
    end
    lambda,z = eigen(H[1:m,1:m])
    w = Q[:,1:m]*z 
    return w,lambda
end

#From the Question3 file

function arnoldi_method_1(A,b,m)
    n = size(b)[1]
    Q = zeros(Complex,n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(Complex,m+1,m)
    for k=1:m
        w = A*Q[:,k]
        h, beta, worth = hw1_gs_mv_single(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta
    end
    lambda,z = eigen(H[1:m,1:m])
    w = Q[:,1:m]*z 
    return w,lambda
end

function shiftAndInvertAnorldiMethod(A,mu,b,m)
    n = size(b)[1]
    Q = zeros(Complex,n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(Complex,m+1,m)
    Id= 1*Matrix{Complex}(I,size(A)[1],size(A)[2])
    for k=1:m
        w = (A - mu*Id)\Q[:,k]
        h, beta, worth = hw1_gs_mv_single(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta
    end
    lambda,z = eigen(H[1:m,1:m])
    w = Q[:,1:m]*z 
    return w,lambda
end

function NClosest(t_eigvals, compute_eigvals,n)
    #Return the eigenvalues of A closest to the ones computed by the Arnoldi method, together with their errors.
    eigvals= zeros(Complex,n)
    closest = zeros(Complex,size(compute_eigvals))
    err= zeros(size(compute_eigvals))

    for i in 1:size(compute_eigvals)[1]
        idx = argmin(abs.(t_eigvals .- compute_eigvals[i]))
        closest[i] = t_eigvals[idx]
        err[i] = abs(t_eigvals[idx] - compute_eigvals[i])
    end
        sort_idx = sortperm(err)
        eigvals= closest[sort_idx[1:size(eigvals)[1]]]
        err = err[sort_idx[1:size(eigvals)[1]]]
    return eigvals, err
end




function ComputeCenterAndCercle(t_eigvals, outlier)
    eigs = vec(copy(t_eigvals))   
    n = length(outlier)
    centerMass = zeros(ComplexF64, n)
    radius = zeros(Float64, n)

    for i in 1:n
        t = deleteat!(copy(outlier), i)
        j  = argmin(abs.(eigs .- outlier[i]))  
        t1 = deleteat!(copy(eigs), j)
        centerMass[i] = mean(t)
        radius[i] = maximum(abs.(t1 .- centerMass[i]))
    end

    println("Center of Mass: ", centerMass)
    println("Radius: ", radius)
    return centerMass, radius
end



B=matread("../Matlab/Bwedge.mat")["B"];
B_eigvals =matread("../Matlab/Bwedge.mat")["B_eigvals"];

#B
figure(figsize=(15, 8))

scatter(real(B_eigvals), imag(B_eigvals), label="Eigenvalues")

_, lambda = arnoldi_method_1(B, randn(size(B)[2]), 10)
outlier, err = NClosest(B_eigvals, lambda, 3)
println("Errors for the faster converging eigenvalues after 10 iterations: ")
for i  in 1:3 
    println("Outlier: ", outlier[i], " Error: ", err[i])
end 
    


scatter(real(outlier), imag(outlier), color="red", label="Outliers")

centerMass, radius = ComputeCenterAndCercle(B_eigvals, outlier)
theta = range(0, 2π, length=100)
colors = [:orange, :green, :purple]

for i in 1:length(outlier)
    x = real(centerMass[i]) .+ radius[i] .* cos.(theta)
    y = imag(centerMass[i]) .+ radius[i] .* sin.(theta)

    plot(x, y, color=colors[i], linewidth=2, label="Circle $i")
    scatter([real(centerMass[i])], [imag(centerMass[i])],color=colors[i], marker="x",label="Center of Mass $i")
end
xlabel("Real Part")
ylabel("Imaginary Part")
grid()
legend()
savefig("../Images/Question4/b.png")


ratiosConvergence =radius ./ abs.(outlier .- centerMass)

println("Ratios of Convergence:")
for i in 1:length(outlier)
    color = colors[i]
    println("Outlier related to Circle $i and Center of Mass $i (color $color): ", outlier[i], " Ratio: ", ratiosConvergence[i])
end

#C 

println("Eigenvalues of B: ", B_eigvals)
println("NUmber of Eigenvalues of B: ", length(B_eigvals))
m=[2,4,8,10,20,30,40]

figure(figsize=(15, 8))
xlabel("Real Part")
ylabel("Imaginary Part")
xticks([-50, -40, -30, -20, -10, 0,10])
yticks([-10, -5, 0, 5, 10])

b= randn(size(B)[2])
for (i, m) in enumerate([2,4,8,10])
    subplot(2, 2, i)
    _, lambda = arnoldi_method_1(B,b, m)
    scatter(real(B_eigvals), imag(B_eigvals),marker="o", color="blue", label="All eigenvalues")
    scatter(real(lambda), imag(lambda),marker="x", color="red", label="iteration $m")
    title("Arnoldi Method with m = $m")
    legend()
    grid()


end 
savefig("../Images/Question4/c1.png")
figure(figsize=(15, 8))

xlabel("Real Part")
ylabel("Imaginary Part")
xticks([-50, -40, -30, -20, -10, 0,10])
yticks([-10, -5, 0, 5, 10])


for (i, m) in enumerate([20,30,40])
    subplot(2, 2, i)
    _, lambda = arnoldi_method_1(B,b, m)
    scatter(real(B_eigvals), imag(B_eigvals),marker="o", color="blue", label="All eigenvalues")
    scatter(real(lambda), imag(lambda),marker="x", color="red", label="iteration $m")
    title("Arnoldi Method with m = $m")
    legend()
    grid()


end 
savefig("../Images/Question4/c2.png")


#Try to know how many iteration to achieve 10^-10 error on a at least one eigenvalue
for m in 1:50
    _, lambda = arnoldi_method_1(B,b, m)
    closest_eigvals,err = NClosest(B_eigvals, lambda, length(lambda))
    if err[1] < 1e-10# Because err are sorted in ascending order.
        println("For m = $m, we have at least one eigenvalue with error < 10^-10")
        println("The eigenvalue is: ", closest_eigvals[1], " with error: ", err[1])
        break
    end
end



#D
lambda_target = -9.8 + 2im
real_lambda_target = B_eigvals[argmin(abs.(B_eigvals .- lambda_target))]
eigvals = zeros(ComplexF64,3,length(B_eigvals))
sigma_shift= [-10,-7+2im,-9.8+1.5im]
transformed_lambda_target =zeros(ComplexF64,3)
for i in 1:3
    eigvals[i,:] = 1 ./ (B_eigvals .- sigma_shift[i])
    transformed_lambda_target[i] = 1 / (real_lambda_target - sigma_shift[i])

end



figure(figsize=(15, 8))
xticks([-1, -0.5, 0, 0.5, 1])
yticks([-1, -0.5, 0, 0.5, 1])
xlabel("Real Part")
ylabel("Imaginary Part")

for i in 1:3
    subplot(1, 3, i)
    scatter( real(eigvals[i,:]), imag(eigvals[i,:]), label="transformed eigenvalues", color="blue", marker="o")
    scatter([real(transformed_lambda_target[i])], [imag(transformed_lambda_target[i])], color="red", marker="x", label="eigenvalue we want")
    title("\$\\sigma = $(sigma_shift[i])\$")
    legend()
end
savefig("../Images/Question4/d.png")


# E

m=[10,20,30]
b= ones(size(B)[2])
for i in 1:length(sigma_shift)
    for j in 1:length(m)
        _, lambda3 = shiftAndInvertAnorldiMethod(B, sigma_shift[i],b, m[j])
        lambda_orig = sigma_shift[i] .+ 1 ./ lambda3                    
        closest_idx = argmin(abs.(lambda_orig .- real_lambda_target))   
        err= abs(lambda_orig[closest_idx] - real_lambda_target)  
        closest_eig = lambda3[closest_idx]    

        println("For sigma = $(sigma_shift[i]) and m = $(m[j]) : error = $(err), closest eigenvalue = $(closest_eig)")   
    end
end



