"""
AttachmentBlock
used to create a sphere and attach the sphere to the garment
in order to make Franka catch the garment smoothly
"""

import numpy as np
import torch
from isaacsim.core.api.objects import DynamicSphere
from pxr import PhysxSchema, UsdPhysics, UsdGeom, Usd
from isaacsim.core.utils.prims import delete_prim


class AttachmentBlock:
    def __init__(
        self, world, stage, prim_path="/World/AttachmentBlock", garment_path=None
    ):
        """
        Args:
        - prim_path: The prim position of 'AttachmentBlock' directory
        - garment_path: the prims of all the garment in the stage
        """
        self.world = world
        self.stage = stage
        self.root_prim_path = prim_path
        self.garment_path = garment_path
        self.garment_num = len(garment_path)
        self.attachment_path_list = []
        for i in range(self.garment_num):
            self.attachment_path_list.append(garment_path[i] + f"/mesh/attachment")

    def create_block(self, block_name, block_position, block_visible, scale=None):
        self.block_path = self.root_prim_path + "/" + block_name
        if scale is None:
            scale = np.array([0.01, 0.01, 0.01])
        else:
            scale = np.array(scale)
        self.block = DynamicSphere(
            prim_path=self.block_path,
            color=np.array([1.0, 0.0, 0.0]),
            name=block_name,
            position=block_position,
            scale=scale,
            mass=10.0,
            visible=block_visible,
        )
        self.world.scene.add(self.block)
        self.move_block_controller = self.block._rigid_prim_view
        # Keep a dynamic actor for PhysX attachment but avoid contact impulses.
        self.move_block_controller.disable_gravities()
        PhysxSchema.PhysxRigidBodyAPI.Apply(self.block.prim).CreateDisableGravityAttr().Set(True)
        UsdPhysics.CollisionAPI(self.block.prim).GetCollisionEnabledAttr().Set(False)
        return self.move_block_controller

    def attach(self):
        # Only the nearest physical contact can create a constraint.
        block = self.get_block_position().cpu().numpy().reshape(3)
        distances = []
        for path in self.garment_path:
            mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(path + "/mesh/mesh"))
            mat = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            xyz = np.asarray(mesh.GetPointsAttr().Get()) @ mat[:3,:3] + mat[3,:3]
            distances.append(float(np.linalg.norm(xyz-block,axis=1).min()))
        self.active = int(np.argmin(distances))
        print("CONTACT",self.active,distances[self.active])
        self.bound = distances[self.active] <= .04
        if self.bound:
            i = self.active
            attachment = PhysxSchema.PhysxPhysicsAttachment.Define(
                self.stage, self.attachment_path_list[i]
            )
            print("self.attachment_path_list[i]:",self.attachment_path_list[i])
            attachment.GetActor0Rel().SetTargets([self.garment_path[i] + "/mesh/mesh"])
            attachment.GetActor1Rel().SetTargets([self.block_path])
            att = PhysxSchema.PhysxAutoAttachmentAPI(attachment.GetPrim())
            att.Apply(attachment.GetPrim())
            _ = att.CreateDeformableVertexOverlapOffsetAttr(defaultValue=0.04)

    def carried_to_target(self):
        """Check cloth proximity at the end of transport, before release."""
        block = self.get_block_position().cpu().numpy().reshape(3)
        for path in [self.garment_path[self.active]]:
            mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(path + "/mesh/mesh"))
            points = np.asarray(mesh.GetPointsAttr().Get())
            transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            xyz = points @ transform[:3, :3] + transform[3, :3]
            # Require both a nearby vertex and the bulk of the cloth near the drop site.
            if (np.min(np.linalg.norm(xyz - block, axis=1)) < 0.05 and
                    np.linalg.norm(xyz.mean(0)[:2] - block[:2]) < 0.20):
                return True
        return False

    def detach(self):
        # delete all the attachment related to the sphere
        for i in range(self.garment_num):
            if self.stage.GetPrimAtPath(self.attachment_path_list[i]).IsValid():
                delete_prim(self.attachment_path_list[i])

    def set_block_position(self, grasp_point, grasp_orientations=None):
        """
        use this function curiously, there may be some mistakes.
        """
        position = np.asarray(grasp_point, dtype=np.float32).reshape(-1)
        if position.size != 3:
            raise ValueError(f"grasp_point must contain 3 values, got shape {np.shape(grasp_point)}")

        if grasp_orientations is None:
            grasp_orientations = [1.0, 0.0, 0.0, 0.0]
        orientation = np.asarray(grasp_orientations, dtype=np.float32).reshape(-1)
        if orientation.size != 4:
            raise ValueError(
                f"grasp_orientations must contain 4 values, got shape {np.shape(grasp_orientations)}"
            )

        self.block.set_world_pose(position=position, orientation=orientation)
        self.block.set_linear_velocity(torch.zeros(3))
        self.block.set_angular_velocity(torch.zeros(3))
        for _ in range(3):
            self.world.step(render=True)

    def get_block_position(self):
        pos, rot = self.move_block_controller.get_world_poses()
        return pos

    def set_block_velocity(self, cmd):
        """
        set block velocity
        """
        self.move_block_controller.set_velocities(cmd)

    def enable_gravity(self):
        self.move_block_controller.enable_gravities()

    def disable_gravity(self):
        self.move_block_controller.disable_gravities()
        PhysxSchema.PhysxRigidBodyAPI.Apply(self.block.prim).CreateDisableGravityAttr().Set(True)
        UsdPhysics.CollisionAPI(self.block.prim).GetCollisionEnabledAttr().Set(False)

    def disable_rigid_body_physics(self):
        self.block.disable_rigid_body_physics()

    def enable_rigid_body_physics(self):
        self.block.enable_rigid_body_physics()
