using OrdinaryDiffEqSDC
using SciMLBase
using OrdinaryDiffEqNonlinearSolve: NLNewton
using Test

@testset "the inexact κ ramp is geometric and ends at κ_base" begin
    alg = SDC(num_sweeps = 4, is_inexact = true)
    κ_base = OrdinaryDiffEqSDC._nlalg_get_κ(alg.nlsolve)
    κs = [OrdinaryDiffEqSDC.sdc_nlsolve_κ(alg, k) for k in 1:4]
    @test κs[1] == 1
    @test κs[end] ≈ κ_base
    @test κs ≈ κ_base .^ ((0:3) ./ 3)
    @test issorted(κs; rev = true)
    exact = SDC(num_sweeps = 4)
    @test all(OrdinaryDiffEqSDC.sdc_nlsolve_κ(exact, k) == κ_base for k in 1:4)
end

@testset "the first-iteration gate is extended, not shadowed" begin
    @test parentmodule(OrdinaryDiffEqSDC.nlsolve_η_first_iteration) !== OrdinaryDiffEqSDC
end

@testset "is_inexact is validated at construction" begin
    @test_throws ArgumentError SDC(num_sweeps = 1, is_inexact = true)
    @test_throws ArgumentError SDC(num_sweeps = 4, is_inexact = true, nlsolve = NLNewton(κ = 1.0))
    @test_throws ArgumentError SDC(num_sweeps = 4, is_inexact = true, nlsolve = NLNewton(κ = 0.0))
    @test SDC(num_sweeps = 2, is_inexact = true) isa SDC
end