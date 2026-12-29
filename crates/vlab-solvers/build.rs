include!("../metal_build.rs");

fn main() {
    compile_metal_bridge(
        "src/trajectory/metal.m",
        "src/trajectory/encode.metal",
        "trajectory_metal.o",
        "vlab_trajectory_metal",
    );
}
