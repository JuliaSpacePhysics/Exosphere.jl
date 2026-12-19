module ExosphereAtomixExt

using Atomix: Atomix
using Exosphere: Exosphere

@inline function Exosphere._atomic_add_linear!(
        arr::AbstractArray{FT}, lin::Int, val::FT,
    ) where {FT <: Base.IEEEFloat}
    @inbounds Atomix.@atomic arr[lin] += val
    return nothing
end

end # module ExosphereAtomixExt
