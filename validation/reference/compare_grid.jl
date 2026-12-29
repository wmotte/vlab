# Additional spin grids and RF sensitivity checks for the second 100-design suite.
# The shared answer function keeps the phantom, signs, timing and receiver unchanged.
include(joinpath(@__DIR__, "fair.jl"))

# Sensitivity check for this benchmark's Pulseq 1.5 files. KomaMRIFiles
# 0.12.0 places the knots of raster-sampled pulses at the sample centres.
# Hold the first and last values to their bin edges, preserving the
# absolute centre, phase, sample times, block durations and all other events.
function extend_edges(seq)
    dt = seq.DEF["RadiofrequencyRasterTime"]
    function extended(r)
        if !(r.T isa Number && r.A isa AbstractVector && length(r.A) >= 2)
            return r  # explicitly timed block pulses, or no pulse
        end
        n = length(r.A)
        isapprox(r.T, (n - 1) * dt; atol=1e-12, rtol=0) || error("unexpected RF grid")
        r.delay >= dt/2 - 1e-12 || error("unexpected delay")
        intervals = vcat(dt/2, fill(dt, n - 1), dt/2)
        return RF(vcat(first(r.A), r.A, last(r.A)), intervals, r.Δf, max(0.0, r.delay - dt/2);
                  center=r.center + dt/2, ϕ=r.ϕ, use=r.use)
    end
    rf = map(extended, seq.RF)
    return Sequence(seq.GR, rf, seq.ADC, seq.DUR, seq.EXT, seq.DEF)
end

function variants(tasks, grids, output)
    raw = JSON.parsefile(grids)
    points = Dict(k => reduce(hcat, [Float64.(axis) for axis in grid]) for (k,grid) in raw)
    for u in values(points)
        size(u) == (16384, 4) || error("expected 16384 spins")
        all(x -> isfinite(x) && 0.0 < x < 1.0, u) || error("invalid grid")
    end
    settings = [("fine_lattice", "lattice", 5e-6, identity),
                ("short_lattice", "lattice", 1e-6, identity),
                ("edges_lattice", "lattice", 5e-6, extend_edges),
                ("edges1_lattice", "lattice", 1e-6, extend_edges),
                ("quarter_lattice", "lattice", 0.25e-6, extend_edges),
                ("quarter_sobol", "sobol", 0.25e-6, extend_edges)]
    isfile(output) && error("choose a new output file")
    open(output, "w") do out
        for task in JSON.parsefile(tasks)
            row = Dict{String,Any}("name" => task["name"])
            for (name, grid, dt, adjust) in settings
                params = Dict{String,Any}("precision" => "f64", "Δt_rf" => dt)
                row[name] = try
                    answer(task, points[grid], params; transform=adjust)
                catch e
                    e isa InterruptException && rethrow()
                    Dict("error" => first(sprint(showerror, e), 200))
                end
            end
            println(out, JSON.json(row))
            flush(out)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    variants(ARGS...)
end
