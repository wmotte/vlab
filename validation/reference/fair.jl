# The designs of `fair.py` in KomaMRI.jl, on spins that Python placed.
#
#   julia --project=validation -t 4 validation/reference/fair.jl tasks.json spins.json answers.jsonl
#
# KomaMRI turns spins clockwise and adds pulse phases anticlockwise, so b0 changes sign here.
using KomaMRIBase, KomaMRIFiles, KomaMRICore, JSON

const FINE = Dict{String,Any}("precision" => "f64", "Δt_rf" => 5e-6)
const SETTINGS = [("default, 1024 random", "random", 2^10, Dict{String,Any}()),
    ("default, 16384 random", "random", 2^14, Dict{String,Any}()),
    ("fine, 16384 random", "random", 2^14, FINE),
    ("default, 16384 even", "sobol", 2^14, Dict{String,Any}()),
    ("fine, 16384 even", "sobol", 2^14, FINE)]

function answer(task, u, settings; transform=identity)
    seq = transform(read_seq(task["file"]))
    size = seq.DEF["VoxelSize"]
    n = Base.size(u, 1)
    x, y, z = [(u[:, i] .- 0.5) .* size[i] for i in 1:3]
    rate = 1 / task["t2star"] - 1 / task["t2"]
    Δw = -2π * task["b0"] .+ rate .* tan.(π .* (u[:, 4] .- 0.5))
    o = ones(n)
    spins = Phantom(; x, y, z, ρ=o, T1=task["t1"] .* o, T2=task["t2"] .* o, T2s=task["t2"] .* o, Δw)
    train = seq
    for _ in 2:task["cycles"]
        train = train + seq
    end
    task["b1"] == 1 || (train = (task["b1"] + 0.0im) * train)
    parameters = merge(Dict{String,Any}("gpu" => false, "return_type" => "mat"), settings)
    signal = redirect_stdout(() -> simulate(spins, train, Scanner(); sim_params=parameters), devnull)
    times = get_adc_sampling_times(seq)
    length(signal) == task["cycles"] * length(times) || error("unexpected sample count")
    all(isfinite, signal) || error("invalid complex signal")
    last = vec(signal)[end-length(times)+1:end] ./ n
    return Dict("signal" => [[real(s), imag(s)] for s in last], "times" => times)
end

function main(tasks, spins, answers)
    raw = JSON.parsefile(spins)
    place = Dict(k => [reduce(hcat, [Float64.(axis) for axis in draw]) for draw in v] for (k, v) in raw)
    open(answers, "a") do out
        for task in JSON.parsefile(tasks)
            found = Dict{String,Any}("name" => task["name"])
            for (label, kind, n, settings) in SETTINGS
                start = time()
                found[label] = try
                    Any[answer(task, u[1:n, :], settings) for u in place[kind]]
                catch e
                    Dict("error" => first(sprint(showerror, e), 200))
                end
                found[label*" s"] = (time() - start) / length(place[kind])
            end
            println(out, JSON.json(found))
            flush(out)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
