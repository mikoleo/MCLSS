using LinearAlgebra, CPUTime

include("./naive_hessenberg_red.jl")
include("./alpha_example.jl")

function Heisenberg_reduction_Lecture(A)
    n=size(A,1)
    for k in 1:(n-2)
         x=A[k+1:n,k]
        z= x - norm(x)*[1; zeros(n-k-1)]
        u=z /norm(z)
        A[k+1:n,k:n] = A[k+1:n,k:n] - 2*u*(u' * A[k+1:n,k:n]) 
        A[1:n,k+1:n] = A[1:n,k+1:n] - 2*(A[1:n,k+1:n]*u)*u'
    end 
    return A
end 

#C)
M=[10,100,200,300,400]
for m in M
    t_naive=0
    t_lecture=0
    for i in 1:10
       local A= alpha_example(1,m)
       t_lecture += @CPUelapsed Heisenberg_reduction_Lecture(A)
       t_naive += @CPUelapsed naive_hessenberg_red(A)
    end 
    println("m = ", m, " t_naive = ", t_naive/10, " t_lecture = ", t_lecture/10)
end

#D)
eps=[0.4,0.1,0.01,0.001,1e10-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,0]
sigma=[0,1]
Id =Matrix{Float64}(I,2,2)

for s in sigma
    for e in eps
        local  A =[3 2; e 1]
        local H = A - s*Id
        q,r = qr(H)
        H1 = r*q + s*Id
        println("sigma = ", s, " epsilon = ", e, " H1 = ",abs(H1[2,1]))
    end 
end 