using Pkg, Plots, MAT, Statistics, LinearAlgebra, CPUTime,Random

Pkg.add("MAT")

function init(faces)
    n = size(faces)[1]*size(faces)[2]
    m = size(faces)[3]
    X= Matrix{Int64}(undef, n, m)
    for i in 1:m
        X[:,i] = vec(faces[:,:,i])
    end
    return X
end



function powermethodC1Error(A, b, m)
    lambda_star = maximum(eigvals(A))
    error = zeros(m)
    v = b/norm(b)
    for i in 1:m
        w = A*v
        v = w/norm(w)
        error[i] = abs(lambda_star - (v'*A*v))/abs(lambda_star)
    end
    lambda = v'*A*v
    return v, lambda, error

    
end

function powermethodC2Error(Xc, b, m)
    lambda_star = maximum(eigvals(Xc*Xc'/(size(Xc)[2]-1)))
    error = zeros(m)
    v = b/norm(b)
    M=size(Xc)[2]
    for i in 1:m
        w = (Xc*(Xc'*v))/(M-1)
        v = w/norm(w)
        error[i] = abs(lambda_star - (v'*Xc*Xc'*v)/(M-1))/abs(lambda_star)
    end
    lambda = (v'*Xc*Xc'*v)/(M-1)
    return v, lambda, error

    
end

function powermethodC1(A,b,m)
    v = b/norm(b)
    for _ in 1:m
        w = A*v
        v = w/norm(w)
    end
    lambda = v'*A*v
    return v, lambda
end 

function powermethodC2(Xc, b, m)
    v = b/norm(b)
    M=size(Xc)[2]
    for _ in 1:m
        w = (Xc*(Xc'*v))/(M-1)
        v = w/norm(w)
    end
    lambda = (v'*Xc*Xc'*v)/(M-1)
    return v, lambda

    
end

function questionC(Xc, n)
    m = size(Xc)[2]
    C = 1/(m-1) * (Xc * Xc')
    lambda_star = maximum(eigvals(C))
    println("Maximum eigenvalue of C: ", lambda_star)

    #Mesure the time  Method 1 and Method 2

    #compilation
    powermethod(C, ones(size(C)[2]), n)
    t=0
    for _ in 1:100
        t += @CPUelapsed powermethodC1(C, randn(size(C)[2]), n)
    end 
    println("Method b 1-2")
    println("Mean over 100 runs, random b: Time taken to compute power method with C for ", n, " iterations: ", round(t/100*1000, digits=2), " ms")
    t =0 

    #compilation
    powermethodC2(Xc, ones(size(Xc)[1]), n)
    for _ in 1:100
        t += @CPUelapsed powermethodC2(Xc, randn(size(Xc)[1]), n)
    end
    println("Method b 3")
    println("Mean over 100 runs, random b: Time taken to compute power method with Xc for ", n, " iterations: ", round(t/100*1000, digits=2), " ms")

    #Plot eigenvector for which this method converges 
    eigenface1, _ = powermethodC1(C, ones(size(C)[2]), n)
    eigenface2, _ = powermethodC2(Xc, ones(size(Xc)[1]), n)

    eigenface1 = reshape(eigenface1, 64, 64)
    eigenface2 = reshape(eigenface2, 64, 64)


    p_face = heatmap(eigenface1; color = :grays, yflip = true, framestyle = :box)
    savefig(p_face, "../Images/Question7/eigenface_c_method_C.png")

    p_face = heatmap(eigenface2; color = :grays, yflip = true, framestyle = :box)
    savefig(p_face, "../Images/Question7/eigenface_c_method_Xc.png")

    # Mesure error for both methods

    _,_,error_method1 = powermethodC1Error(C,  ones(size(C)[2]), n)
    _,_,error_method2 = powermethodC2Error(Xc,  randn(size(Xc)[1]), n)

    p= plot(1:n, error_method1, yscale=:log10, marker=:o,color=:blue,linestyle=:solid, xlabel="iteration", ylabel="err", legend=true,label=["method with C"])
    plot!(p, 1:n, error_method2, yscale=:log10, marker=:o,color=:red,label=["method with Xc"])
    savefig(p, "../Images/Question7/C_error.png")

end

function powermethod(A, b, m)

    lambda_star = maximum(eigvals(A))
    error = zeros(m)
    v = b/norm(b)
    F =lu(A)
    L=F.L
    U=F.U
    for i in 1:m
        w = U\(L\v)
        v = w/norm(v)
        error[i] = abs(lambda_star - (v'*A*v))/abs(lambda_star)
    end
    lambda = v'*A*v
    return v, lambda
end


function hw1_gs_mv_single(Q,w,k)
    Qk = Q[:,1:k]
    h= Qk'*w
    w = w - Qk*h 
    beta = norm(w)
    return h, beta, w
end


function questionD(Xc, m)

    m1 = size(Xc)[2]
    C = 1/(m1-1) * (Xc * Xc')
    error = zeros(5,m)

    #Arnoldi 
    b = ones(size(Xc')[2])
    n = size(b)[1]
    Q = zeros(ComplexF64,n,m+1)
    Q[:,1] = b/norm(b)
    H= zeros(ComplexF64,m+1,m)
    for k=1:m
        w = Xc*(Xc'*Q[:,k])/(m1-1)
        h, beta, worth = hw1_gs_mv_single(Q,w,k)
        H[1:k,k] = h
        H[k+1,k] = beta
        Q[:,k+1] = worth/beta

        # Compute error for the 5 largest eigenvalues along the iterations
        lambda,z = eigen(H[1:k,1:k])
        w = Q[:,1:k]*z 
        for j in 1:5
            if k < j
                error[j,k] = NaN
                continue
            end
            lambda_k_j = lambda[end-j+1]
            x = w[:,end-j+1]
            error[j,k] = norm(Xc*(Xc'*x)/(m1-1) - lambda_k_j*x)/norm(Xc*(Xc'*x)/(m1-1))
        end
    end
    # plot the 5 largest eigenvalues error along the iterations
        
    lambda, z = eigen(H[1:m,1:m])
    lambda_5 = real.(lambda[end:-1:end-4])
    X = real.(Q[:,1:m]*z[:,end:-1:end-4])
    println("Five largest eigenvalues: ", lambda_5)

    # plot the 5 errors on the same graph
    p = plot(yscale=:log10, xlabel="iteration", ylabel="relative residual", legend=:topright, framestyle=:box)
    for j in 1:5
        plot!(p, 1:m, error[j,:], marker=:circle, markersize=2, label="λ$j")
    end
    savefig(p, "../Images/Question7/arnoldi_residual.png")

    # five eigenfaces
    faces = [heatmap(reshape(X[:,j]/norm(X[:,j]), 64, 64); color=:grays, yflip=true,
                     framestyle=:box, colorbar=false, title="λ$j") for j in 1:5]
    p_faces = plot(faces..., layout=(1,5), size=(1250,280))
    savefig(p_faces, "../Images/Question7/arnoldi_eigenfaces.png")




end 
faces = matread("../Matlab/olivetti_faces.mat")["faces"]
#A)
# p = heatmap(faces[:, :, 394]; color = :grays, yflip = true, framestyle = :box)
# savefig(p, "../Images/Question7/face394.png")

#B)
X = init(faces)

X_mean = mean(X, dims=2)
Xc = X .- X_mean
C = 1/(size(Xc)[2]-1) * (Xc * Xc')



# # Size of Xc and C
# println("Size of Xc matrix: ", size(Xc))
# println("Size of C matrix: ", size(C))

# p =heatmap(reshape(X_mean, 64, 64),color=:grays, yflip=true, framestyle=:box)
# savefig(p, "../Images/Question7/mean_face.png")



# t = @elapsed Xc * Xc' 
# println("CPU Time taken to compute C: ", round(t, digits=2), " seconds")

# m = 100

# t = @elapsed for i in 1:m
#     C * randn(size(C, 2))
# end
# println("CPU Time taken to compute C*b for ", m, " random vectors: ", round(t, digits=2), " seconds")

# t = @elapsed for i in 1:m
#     Xc' * (Xc * randn(size(Xc, 2)))
# end
# println("CPU Time taken to compute Xc'*(Xc*b) for ", m, " random vectors: ", round(t, digits=2), " seconds")

#C)
#questionC(Xc, 30)

#D)

#questionD(Xc, 30)
