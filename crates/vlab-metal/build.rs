include!("../metal_build.rs");

fn main() {
    compile_metal_bridge("src/solvers.m", "src/solvers.metal", "solvers.o", "vlab_metal");
}
