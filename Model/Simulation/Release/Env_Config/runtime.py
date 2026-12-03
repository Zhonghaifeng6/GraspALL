"""Shared Isaac Sim 4.5 runtime configuration."""


def configure_gpu_physics(world):
    physics = world.get_physics_context()
    physics.enable_ccd(True)
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("gpu")
    physics.enable_stablization(True)
    physics.set_solver_type("TGS")
    physics.set_gpu_max_rigid_contact_count(10_240_000)
    physics.set_gpu_max_rigid_patch_count(10_240_000)
    return physics
