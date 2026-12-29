# The sequences and the flow phase of `ordinary.py` in KomaMRI.jl, on spins that Python placed.
# KomaMRI turns spins clockwise and adds pulse phases anticlockwise, so b0 changes sign here.
using KomaMRIBase, KomaMRIFiles, KomaMRICore, JSON

const SETTINGS = Dict("default" => Dict{String,Any}(), "fine" => Dict{String,Any}("precision" => "f64", "Δt_rf" => 5e-6))

function run(spins, seq, settings)
    parameters = merge(Dict{String,Any}("gpu" => false, "return_type" => "mat"), settings)
    signal = redirect_stdout(() -> simulate(spins, seq, Scanner(); sim_params=parameters), devnull)
    return vec(signal) ./ length(spins.x)
end

pairs_of(s) = [[real(v), imag(v)] for v in s]

function main(input, output)
    data = JSON.parsefile(input)
    u = reduce(hcat, [Float64.(axis) for axis in data["spins"]])
    o = ones(size(u, 1))
    out = Dict{String,Any}("sequences" => Dict{String,Any}(), "flow" => Any[])
    for task in data["tasks"]
        seq = read_seq(task["file"])
        x, y, z = [(u[:, i] .- 0.5) .* seq.DEF["VoxelSize"][i] for i in 1:3]
        rate = 1 / task["t2star"] - 1 / task["t2"]
        Δw = -2π * task["b0"] .+ rate .* tan.(π .* (u[:, 4] .- 0.5))
        spins = Phantom(; x, y, z, ρ=o, T1=task["t1"] .* o, T2=task["t2"] .* o, T2s=task["t2"] .* o, Δw)
        train = (task["b1"] + 0.0im) * seq
        found = Dict{String,Any}()
        for (key, settings) in SETTINGS
            run(spins[1:64], train, settings)  # compile first
            signal, spent = nothing, Float64[]
            for _ in 1:data["repeats"]
                push!(spent, @elapsed signal = run(spins, train, settings))
            end
            found[key] = Dict("signal" => pairs_of(signal), "times" => get_adc_sampling_times(seq), "s" => sort(spent)[(end + 1) ÷ 2])
        end
        out["sequences"][task["name"]] = found
    end
    seq = read_seq(data["flow"]["file"])
    for v in data["flow"]["speeds"]
        T = 1.0  # s, longer than the sequence
        x, y, z = [(u[:, i] .- 0.5) .* 1e-3 for i in 1:3]
        still = Dict(:x => x, :y => y, :z => z, :T1 => 1.292 .* o, :T2 => 0.046 .* o)
        spins = v == 0 ? Phantom(; still...) : Phantom(; still..., motion=translate(v * T, 0.0, 0.0, TimeRange(0.0, T)))
        push!(out["flow"], [f(run(spins, seq, SETTINGS["fine"])[1]) for f in (real, imag)])
    end
    write(output, JSON.json(out))
end

main(ARGS...)
