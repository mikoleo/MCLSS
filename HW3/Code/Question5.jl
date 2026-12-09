using Random,LinearAlgebra, CPUTime


function TaylorExpTruncWithSquaring(A,m,j)
    B = A /2^j
    B_pow = B
    T= Matrix{Float64}(I, size(B,1), size(B,2))+ B
    for j in 2:m
        B_pow = B_pow * B / j
        T += B_pow
    end
    for _ in 1:j
        T = T*T
    end
    return T
end

function TaylorExp(A)
    #Reach error of 10^-12
    T= A + Matrix{Float64}(I, size(A,1), size(A,2))
    A_pow = A
    j=2
    for j in 2:25
        A_pow = A_pow * A / j
        T += A_pow
    end
end 

n=256; 
Random.seed!(0)
A=randn(n,n);
A=A/opnorm(A); 
A=A-3*I;

M =[1, 2, 3, 4, 5,6,7]
J =[0, 1, 2, 3, 4,5,6,7]


#a)
# println("Question a)")
# Aexp= exp(A);
# for j in J
#     for m in M
#         r = TaylorExpTruncWithSquaring(A, m, j)
#         error = log10(opnorm(r-Aexp))
#         println("j = $j, m = $m, error = $error")

#     end
# end

#b)
# println("Question b)")
# TaylorExpTruncWithSquaring(A, 1, 0)
# for j in J
#     for m in M
#         t=0
#         for i in 1:50
#             t += @CPUelapsed TaylorExpTruncWithSquaring(A, m, j)
#         end 
#          println("j = $j, m = $m, time = $(t/50*1000) ms")
#     end    
# end

# #c)
# println("Question c)")
# t=0
# for i in 1:10
#    global t+= @CPUelapsed TaylorExp(A)
# end
# println("Average time for TaylorExpOnly: $(t/10*1000) ms")