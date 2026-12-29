# The strange designs in KomaMRI.jl. Reads a list of tasks and writes the signal at the asked times.
#
#   julia --project=validation -t 4 validation/reference/koma.jl tasks.json answers.json
#
# A task: {file, t1, t2, t2star, b0, b1, cycles, times} with seconds and hertz. "plain" has the
# default steps of KomaMRI and 1024 spins. "fine" has ten times smaller steps, double precision and
# four draws of 16384 spins, so that chance can be told from error.
#
# KomaMRI turns spins clockwise and adds pulse phases anticlockwise, so b0 changes sign here. In
# a file with a frequency offset it does not: there KomaMRI has pulse and spin turn the same way.
using KomaMRIBase, KomaMRIFiles, KomaMRICore, JSON, Random

const SETTINGS = Dict(
    "plain" => (2^10, Dict{String,Any}("gpu" => false, "return_type" => "mat")),
    "fine" => (2^14, Dict{String,Any}("gpu" => false, "return_type" => "mat", "precision" => "f64",
        "Δt_rf" => 5e-6)),
)

"Evenly spread numbers between 0 and 1 in an order of their own, so that the axes do not move together."
spread(n, rng) = (shuffle(rng, 0:n-1) .+ 0.5) ./ n

function answer(task, n, settings, seed)
    rng = Xoshiro(seed)
    seq = read_seq(task["file"])
    span = get(seq.DEF, "VoxelSpan", [1, 1, 1])
    size = seq.DEF["VoxelSize"] .* span
    grid = get_adc_sampling_times(seq)
    at = [argmin(abs.(grid .- t)) for t in task["times"]]
    x, y, z = [(spread(n, rng) .- 0.5) .* s for s in size]
    rate = 1 / task["t2star"] - 1 / task["t2"]
    side = any(rf -> any(!iszero, rf.Δf), seq.RF) ? 1 : -1
    Δw = side * 2π * task["b0"] .+ rate .* tan.(π .* (spread(n, rng) .- 0.5))
    o = ones(n)
    spins = Phantom(; x, y, z, ρ=o, T1=task["t1"] .* o, T2=task["t2"] .* o, T2s=task["t2"] .* o, Δw)
    train = seq
    for _ in 2:task["cycles"]
        train = train + seq
    end
    task["b1"] == 1 || (train = (task["b1"] + 0.0im) * train)
    signal = redirect_stdout(() -> simulate(spins, train, Scanner(); sim_params=copy(settings)), devnull)
    last = vec(signal)[end-length(grid)+1:end] .* (prod(span) / n)
    return [[real(s), imag(s)] for s in last[at]]
end

function main(tasks, answers)
    out = []
    for task in JSON.parsefile(tasks)
        found = Dict{String,Any}("name" => task["name"])
        for (label, (n, settings)) in SETTINGS
            found[label] = try
                [answer(task, n, settings, seed) for seed in 1:(label == "fine" ? 4 : 1)]
            catch e
                Dict("error" => first(sprint(showerror, e), 200))
            end
        end
        push!(out, found)
        println(task["name"])
        flush(stdout)
    end
    write(answers, JSON.json(out))
end

main(ARGS...)
