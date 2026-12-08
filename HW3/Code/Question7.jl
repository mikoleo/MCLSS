using MAT, Plots

include("create_adjacency.jl")

vars = matread("HW3/Matlab/mysterious_images.mat")
X =vars["X"]

#Draw the animation
function animation(X)
    W=68 
    H=82
    n = size(X,2)
    for i=1:n
        x=X[:,i]
        myimage=reshape(x,W,H)
        p = heatmap(myimage', yflip=true, aspect_ratio=:equal, color=:viridis)
        display(p)
    end
end

#Draw our favorite Image !
function favoriteImage()
    W=68 
    H=82
    x=X[:,155]
    myimage=reshape(x,W,H)
    heatmap(myimage', yflip=true, aspect_ratio=:equal, color=:viridis)
end

#Compute a list of size "index" of index, and value for min and max of the centralities.
function estradaIndex(FJ,A,index)
    W=68 
    H=82
    index_max = Vector{Tuple{Int,Int}}(undef, index)
    index_min = Vector{Tuple{Int,Int}}(undef, index)
    value_max = zeros(index)
    value_min = zeros(index)
    n =size(A,1)
    for k=1:index
        max_temp = -Inf
        min_temp = Inf
        index_max_temp = (1,1)
        index_min_temp = (1,1)
        for i=1:n
            if FJ[i,i] > max_temp && (i,i) ∉ index_max
                index_max_temp = (i,i)
                max_temp = FJ[i,i]
            end
            if FJ[i,i] < min_temp && (i,i) ∉ index_min
                index_min_temp = (i,i)
                min_temp = FJ[i,i]
            end
        end
    value_max[k] = max_temp
    value_min[k] = min_temp
    index_max[k] = index_max_temp
    index_min[k] = index_min_temp
    end
    return value_max, index_max, value_min, index_min 
end 

#Display the i^th image of X
function displayImage(X,i)
    W=68 
    H=82
    x=X[:,i]
    myimage=reshape(x,W,H)
    heatmap(myimage', yflip=true, aspect_ratio=:equal, color=:viridis)
end

#Compute the truncated Taylor series.
function Taylor(A,m)
    n = size(A,1)
    FT =zeros(n,n)
    A_temp = Matrix{Float64}(I,n,n)
    for k=0:m
        FT = FT + A_temp/factorial(k)
        A_temp = A*A_temp
    end
    return FT
end

#Compare the two methods in terms of computational time
function compare(X,N)
    tv_taylor = zeros(N)
    tv_naive = zeros(N)
    for k=1:N
        t0= Int(time_ns()) 
        A = create_adjacency(X,0)
        FT = Taylor(A,3)
        tv_taylor[k] = (Int(time_ns()) -t0)/1e9
        t0= Int(time_ns()) 
        D,V = eigen(A)
        F = Diagonal(exp.(D))
        FJ = V*F*inv(V)
        tv_naive[k] = (Int(time_ns()) -t0)/1e9
    end 
    return sum(tv_naive)/N, sum(tv_taylor)/N
end

#Compute centralities with Taylor for the whole set.
#Return a list of the centralities ordered from the best to the least.
function estradaIndexWithTaylor(X)
    A = create_adjacency(X,0)
    FT = Taylor(A,3)
    n= size(A,1)
    return estradaIndex(FT,A,n)
end


#Compute centralities index with Julia for the whole set.
#Return a list of the centralities ordered from the best to the least.
function estradaIndexWithJulia(X)
    A = create_adjacency(X,0)
    D,V = eigen(A)
    F = Diagonal(exp.(D))
    FJ = V*F*inv(V)
    n= size(A,1)
    return estradaIndex(FJ, A,n)
end


#Compare the accuracy between the two methods and find the first index p such that the two index_max_list are different.
function compare_Taylor_Julia()
    value_max, index_max, value_min, index_min= estradaIndexWithJulia(X)
    value_max_taylor, index_max_taylor, value_min_taylor, index_min_taylor = estradaIndexWithTaylor(X)
    p_max = findfirst(p -> index_max[p] != index_max_taylor[p],eachindex(index_max))
    p_min = findfirst(p -> index_min[p] != index_min_taylor[p],eachindex(index_min))
    return(p_max, p_min)
end
#a)

#favoriteImage() 

#b)

#animation(X)

#p_max,_ = compare_Taylor_Julia() #gives the maximum p such that the two methods are differents.

#e)

#A =create_adjacency(X,0)
# D,V = eigen(A)
# F = Diagonal(exp.(D))
# FJ = V*F*inv(V)
# value_max, index_max, value_min, index_min =estradaIndex(FJ, A,5)

#f)

#t_naive, t_taylor = compare(X,100)
#p_max,_ = compare_Taylor_Julia()