"""
    randstate([Tm=Vector{Float64}, Tc=Matrix{Float64},] basis::SymplecticBasis; pure=false, rng=Random.default_rng())

Calculate a random Gaussian state in symplectic representation defined by `basis`.
"""
function randstate(::Type{Tm}, ::Type{Tc}, basis::SymplecticBasis{N}; pure = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {Tm,Tc,N<:Int}
    mean, covar = _randstate(rng, basis; pure = pure, ħ = ħ)
    return GaussianState(basis, Tm(mean), Tc(covar), ħ = ħ)
end
randstate(::Type{T}, basis::SymplecticBasis{N}; pure = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {T,N<:Int} = randstate(T,T,basis; pure = pure, ħ = ħ, rng = rng)
function randstate(basis::SymplecticBasis{N}; pure = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {N<:Int}
    mean, covar = _randstate(rng, basis; pure = pure, ħ = ħ)
    return GaussianState(basis, mean, covar, ħ = ħ)
end
randstate(rng::AbstractRNG, ::Type{Tm}, ::Type{Tc}, basis::SymplecticBasis{N}; pure = false, ħ = 2) where {Tm,Tc,N<:Int} = randstate(Tm, Tc, basis; pure = pure, ħ = ħ, rng = rng)
randstate(rng::AbstractRNG, ::Type{T}, basis::SymplecticBasis{N}; pure = false, ħ = 2) where {T,N<:Int} = randstate(T, basis; pure = pure, ħ = ħ, rng = rng)
randstate(rng::AbstractRNG, basis::SymplecticBasis{N}; pure = false, ħ = 2) where {N<:Int} = randstate(basis; pure = pure, ħ = ħ, rng = rng)
function _randstate(rng::AbstractRNG, basis::QuadPairBasis{N}; pure = false, ħ = 2) where {N<:Int}
    nmodes = basis.nmodes
    mean = randn(rng, 2*nmodes)
    covar = zeros(2*nmodes, 2*nmodes)
    symp = randsymplectic(rng, basis)
    # generate pure Gaussian state
    if pure
        mul!(covar, symp, symp')
        covar .*= (ħ/2)
        return mean, covar
    end
    # create buffer for matrix multiplication
    buf = zeros(2*nmodes, 2*nmodes)
    # William decomposition for mixed Gaussian states
    sympeigs = (ħ/2)*(abs.(rand(rng, nmodes)) .+ 1.0)
    will = Diagonal(repeat(sympeigs, inner = 2))
    mul!(covar, symp, mul!(buf, will, symp'))
    return mean, covar
end
function _randstate(rng::AbstractRNG, basis::QuadBlockBasis{N}; pure = false, ħ = 2) where {N<:Int}
    nmodes = basis.nmodes
    mean = randn(rng, 2*nmodes)
    covar = zeros(2*nmodes, 2*nmodes)
    symp = randsymplectic(rng, basis)
    # generate pure Gaussian state
    if pure
        mul!(covar, symp, symp')
        covar .*= (ħ/2)
        return mean, covar
    end
    # create buffer for matrix multiplication
    buf = zeros(2*nmodes, 2*nmodes)
    # William decomposition for mixed Gaussian states
    sympeigs = (ħ/2)*(abs.(rand(rng, nmodes)) .+ 1.0)
    will = Diagonal(repeat(sympeigs, outer = 2))
    mul!(covar, symp, mul!(buf, will, symp'))
    return mean, covar
end

"""
    randunitary([Td=Vector{Float64}, Ts=Matrix{Float64},] basis::SymplecticBasis; passive=false, rng=Random.default_rng())

Calculate a random Gaussian unitary operator in symplectic representation defined by `basis`.
"""
function randunitary(::Type{Td}, ::Type{Ts}, basis::SymplecticBasis{N}; passive = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {Td,Ts,N<:Int}
    disp, symp = _randunitary(rng, basis, passive = passive)
    return GaussianUnitary(basis, Td(disp), Ts(symp), ħ = ħ)
end
randunitary(::Type{T}, basis::SymplecticBasis{N}; passive = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {T,N<:Int} = randunitary(T,T,basis; passive = passive, ħ = ħ, rng = rng)
function randunitary(basis::SymplecticBasis{N}; passive = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {N<:Int}
    disp, symp = _randunitary(rng, basis, passive = passive)
    return GaussianUnitary(basis, disp, symp, ħ = ħ)
end
randunitary(rng::AbstractRNG, ::Type{Td}, ::Type{Ts}, basis::SymplecticBasis{N}; passive = false, ħ = 2) where {Td,Ts,N<:Int} = randunitary(Td, Ts, basis; passive = passive, ħ = ħ, rng = rng)
randunitary(rng::AbstractRNG, ::Type{T}, basis::SymplecticBasis{N}; passive = false, ħ = 2) where {T,N<:Int} = randunitary(T, basis; passive = passive, ħ = ħ, rng = rng)
randunitary(rng::AbstractRNG, basis::SymplecticBasis{N}; passive = false, ħ = 2) where {N<:Int} = randunitary(basis; passive = passive, ħ = ħ, rng = rng)
function _randunitary(rng::AbstractRNG, basis::SymplecticBasis{N}; passive = false) where {N<:Int}
    nmodes = basis.nmodes
    disp = rand(rng, 2*nmodes)
    symp = randsymplectic(rng, basis, passive = passive)
    return disp, symp
end

"""
    randchannel([Td=Vector{Float64}, Tt=Matrix{Float64},] basis::SymplecticBasis; rng=Random.default_rng())

Calculate a random Gaussian channel in symplectic representation defined by `basis`.
"""
function randchannel(::Type{Td}, ::Type{Tt}, basis::SymplecticBasis{N}; ħ = 2, rng::AbstractRNG = Random.default_rng()) where {Td,Tt,N<:Int}
    disp, transform, noise = _randchannel(rng, basis)
    return GaussianChannel(basis, Td(disp), Tt(transform), Tt(noise), ħ = ħ)
end
randchannel(::Type{T}, basis::SymplecticBasis{N}; ħ = 2, rng::AbstractRNG = Random.default_rng()) where {T,N<:Int} = randchannel(T,T,basis; ħ = ħ, rng = rng)
function randchannel(basis::SymplecticBasis{N}; ħ = 2, rng::AbstractRNG = Random.default_rng()) where {N<:Int}
    disp, transform, noise = _randchannel(rng, basis)
    return GaussianChannel(basis, disp, transform, noise, ħ = ħ)
end
randchannel(rng::AbstractRNG, ::Type{Td}, ::Type{Tt}, basis::SymplecticBasis{N}; ħ = 2) where {Td,Tt,N<:Int} = randchannel(Td, Tt, basis; ħ = ħ, rng = rng)
randchannel(rng::AbstractRNG, ::Type{T}, basis::SymplecticBasis{N}; ħ = 2) where {T,N<:Int} = randchannel(T, basis; ħ = ħ, rng = rng)
randchannel(rng::AbstractRNG, basis::SymplecticBasis{N}; ħ = 2) where {N<:Int} = randchannel(basis; ħ = ħ, rng = rng)
function _randchannel(rng::AbstractRNG, basis::SymplecticBasis{N}) where {N<:Int}
    nmodes = basis.nmodes
    disp = randn(rng, 2*nmodes)
    # generate symplectic matrix describing the evolution of the system with N modes
    # and environment with 2N modes
    symp = randsymplectic(rng, typeof(basis)(3*nmodes))
    transform, B = symp[1:2*nmodes, 1:2*nmodes], @view(symp[1:2*nmodes, 2*nmodes+1:6*nmodes])
    # generate noise matrix from evolution of environment
    noise = zeros(2*nmodes, 2*nmodes)
    mul!(noise, B, B')
    return disp, transform, noise
end

"""
    randstellar([Tc=Array{ComplexF64},] basis::SymplecticBasis, rank::Int;
                passive=false, ħ=2, rng=Random.default_rng())

Random stellar state of the given rank. Takes the form of a random core 
supported on multi-indices of total degree at most `rank`, 
together with `randunitary`.
"""
function randstellar(::Type{Tc}, basis::SymplecticBasis{N}, rank::Int;
                     passive = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {Tc,N<:Int}
    core, op = _randstellar(rng, basis, rank; passive = passive, ħ = ħ)
    return StellarState(Tc(core), op)
end
function randstellar(basis::SymplecticBasis{N}, rank::Int;
                     passive = false, ħ = 2, rng::AbstractRNG = Random.default_rng()) where {N<:Int}
    core, op = _randstellar(rng, basis, rank; passive = passive, ħ = ħ)
    return StellarState(core, op)
end
randstellar(rng::AbstractRNG, basis::SymplecticBasis{N}, rank::Int; passive = false, ħ = 2) where {N<:Int} =
    randstellar(basis, rank; passive = passive, ħ = ħ, rng = rng)
function _randstellar(
    rng::AbstractRNG, 
    basis::SymplecticBasis{N}, 
    rank::Int;
    passive = false, 
    ħ = 2
) where {N<:Int}
    rank ≥ 0 || throw(ArgumentError(lazy"The stellar rank must be a nonnegative integer."))
    n = basis.nmodes
    core = zeros(ComplexF64, ntuple(_ -> rank + 1, n))
    @inbounds for I in CartesianIndices(core)
        sum(Tuple(I)) - n ≤ rank && (core[I] = randn(rng, ComplexF64))
    end
    core ./= sqrt(sum(abs2, core))
    return _trimcore(core), randunitary(basis; passive = passive, ħ = ħ, rng = rng)
end

# drop trailing all-zero slices so repeated ladder actions do not inflate the core
function _trimcore(core::AbstractArray{T,N}) where {T,N}
    dims = collect(size(core))
    @inbounds for k in Base.OneTo(N)
        while dims[k] > 1
            slice = ntuple(j -> j == k ? (dims[k]:dims[k]) : (1:dims[j]), N)
            any(!iszero, @view core[slice...]) && break
            dims[k] -= 1
        end
    end
    return core[ntuple(j -> 1:dims[j], N)...]
end

"""
    randsymplectic([T=Matrix{Float64},] basis::SymplecticBasis, passive=false, rng=Random.default_rng())

Generate a random symplectic matrix in the given `basis`. Unless `passive = true`,
each mode scales its quadratures by `u` and `1/u`. The scale `u` is uniform on
`[2 * eps(Float64)^(1/8), 1)` to limit roundoff in pure-state covariances.
"""
function randsymplectic(::Type{T}, basis::SymplecticBasis{N}; passive = false, rng::AbstractRNG = Random.default_rng()) where {T, N<:Int}
    symp = randsymplectic(rng, basis; passive = passive)
    return T(symp)
end
function randsymplectic(rng::AbstractRNG, ::Type{T}, basis::SymplecticBasis{N}; passive = false) where {T, N<:Int}
    symp = randsymplectic(rng, basis; passive = passive)
    return T(symp)
end
randsymplectic(basis::SymplecticBasis{N}; passive = false, rng::AbstractRNG = Random.default_rng()) where {N<:Int} = _randsymplectic(rng, basis, passive = passive)
randsymplectic(rng::AbstractRNG, basis::SymplecticBasis{N}; passive = false) where {N<:Int} = _randsymplectic(rng, basis, passive = passive)

function _rand_squeeze_scales(rng, nmodes)
    scales = rand(rng, nmodes)
    # For the smallest scale u, κ₂(S*S') = u^(-4). The factor of two
    # gives eps * κ₂ ≤ sqrt(eps) / 16, leaving room for eigensolver error.
    minscale = 2 * eps(eltype(scales))^(1/8)
    for i in eachindex(scales)
        while scales[i] < minscale
            scales[i] = rand(rng)
        end
    end
    return scales
end

function _randsymplectic(rng::AbstractRNG, basis::QuadPairBasis{N}; passive = false) where {N<:Int}
    nmodes = basis.nmodes
    # generate random orthogonal symplectic matrix
    O = _rand_orthogonal_symplectic(rng, basis)
    if passive
        return O
    end
    # instead generate random active symplectic matrix
    O′ = _rand_orthogonal_symplectic(rng, basis)
    # direct sum of symplectic matrices for single-mode squeeze transformations
    scales = _rand_squeeze_scales(rng, nmodes)
    squeezes = zeros(2*nmodes, 2*nmodes)
    @inbounds for i in Base.OneTo(nmodes)
        val = scales[i]
        squeezes[2*i-1, 2*i-1] = val
        squeezes[2*i, 2*i] = 1/val
    end
    return O * squeezes * O′
end
function _randsymplectic(rng::AbstractRNG, basis::QuadBlockBasis{N}; passive = false) where {N<:Int}
    nmodes = basis.nmodes
    # generate random orthogonal symplectic matrix
    O = _rand_orthogonal_symplectic(rng, basis)
    if passive
        return O
    end
    # instead generate random active symplectic matrix
    O′ = _rand_orthogonal_symplectic(rng, basis)
    # direct sum of symplectic matrices for single-mode squeeze transformations
    scales = _rand_squeeze_scales(rng, nmodes)
    squeezes = zeros(2*nmodes, 2*nmodes)
    @inbounds for i in Base.OneTo(nmodes)
        val = scales[i]
        squeezes[i, i] = val
        squeezes[i+nmodes, i+nmodes] = 1/val
    end
    return O * squeezes * O′
end


# Generates random orthogonal symplectic matrix by blocking real
# and imaginary parts of a random unitary matrix
function _rand_orthogonal_symplectic(rng::AbstractRNG, basis::QuadPairBasis{N}) where {N<:Int}
    nmodes = basis.nmodes
    U = _rand_unitary(rng, basis)
    O = zeros(2*nmodes, 2*nmodes)
    @inbounds for i in Base.OneTo(nmodes), j in Base.OneTo(nmodes)
        val = U[i,j]
        O[2*i-1,2*j-1] = real(val)
        O[2*i, 2*j-1] = -imag(val)
        O[2*i-1, 2*j] = imag(val)
        O[2*i, 2*j] = real(val)
    end
    return O
end
function _rand_orthogonal_symplectic(rng::AbstractRNG, basis::QuadBlockBasis{N}) where {N<:Int}
    nmodes = basis.nmodes
    U = _rand_unitary(rng, basis)
    O = zeros(2*nmodes, 2*nmodes)
    @inbounds for i in Base.OneTo(nmodes), j in Base.OneTo(nmodes)
        val = U[i,j]
        O[i,j] = real(val)
        O[i+nmodes, j] = -imag(val)
        O[i, j+nmodes] = imag(val)
        O[i+nmodes, j+nmodes] = real(val)
    end
    return O
end
"""
Generates unitary matrix randomly distributed over Haar measure;
see https://arxiv.org/abs/math-ph/0609050 for algorithm.
This approach is faster and creates less allocations than rand(Haar(2), nmodes) from RandomMatrices.jl
"""
function _rand_unitary(rng::AbstractRNG, basis::SymplecticBasis{N}) where {N<:Int}
    nmodes = basis.nmodes
    M = rand(rng, ComplexF64, nmodes, nmodes) ./ sqrt(2.0)
    q, r = qr(M)
    d = Diagonal([r[i, i] / abs(r[i, i]) for i in Base.OneTo(nmodes)])
    return q * d
end