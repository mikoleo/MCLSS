using LinearAlgebra,PyPlot
include("./alpha_example.jl")

function QRMethod(A)
    a= A;
    u = Matrix(I,size(A,1),size(A,2))
    m=0
    while maximum(abs,tril(a,-1)) > 10^(-10)
        q,r = qr(a)
        a = r*q
        u = u*q
        m +=1
    end
    return m
end 


alpha = [10,20,30,40,50,60,70,80,90,100,
         200,300,400,500,600,700,800,900,1000,
         2000,3000,4000,5000,6000,7000,8000,9000,10000,
         20000,30000,40000,50000,60000,70000,80000,90000,100000]

m = zeros(length(alpha))
for (i, a) in enumerate(alpha) 
    A = alpha_example(a,10)
    m[i] = QRMethod(A)
end 
figure(figsize=(12, 8))
semilogx(alpha,m, color="red", linestyle="-", label="Number of iterations")



#B)
# a= alpha_example(1000000,10)
# eig = eigvals(a)
# r = abs(eig[end-1]/eig[end])
# println("Ratio: ", r)
# println("Other ratio with end-3 and end-2 : ", abs(eig[end-3]/eig[end-2]))
# println("Other ratio with end-5 and end-4 : ", abs(eig[end-5]/eig[end-4]))
# println("Other ratio with end-8 and end-6 : ", abs(eig[end-8]/eig[end-6]))

#C)
# N = zeros(length(alpha))
# for ( i, a) in enumerate(alpha)
#     A = alpha_example(a,10)
#     eig = eigvals(A)
#     ratio = abs(eig[end-1]/eig[end])
#     N[i] = ceil(log(10^(-10))/ log(ratio))
# end

# semilogx(alpha,N, color="black", linestyle="--", label="Predicted number of iterations")

# yticks([1000,2000,3000],["1000", "2000", "3000"])
# ylim([0, 3000])
# xticks([10,100,1000,10000,100000],["\$10^{1}\$", "\$10^{2}\$", "\$10^{3}\$", "\$10^{4}\$", "\$10^{5}\$"])
# xlim([10, 100000])
# xlabel("\$\\alpha\$")
# ylabel("Number of iterations")
# grid()
# legend()
savefig("../Images/Question1/fig_iteration_question1.png")

#B)
# alpha = 100000
# A = alpha_example(alpha,3)
# eig = eigvals(A)
# QRMethod(A)
# #Case ligne 2 column 1 qui vas poser probleme 
# println("Last eigenvalue: ", eig[end], " One before last eigenvalue: ", eig[end-1], " Ratio: ", eig[end-1]/eig[end])



