from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .camera import maximum_valid_normalized_radius
from .gpu_renderer import GBuffer, RendererUnavailable, _FRAGMENT_SHADER, _VERTEX_SHADER
from .mesh_cache import MeshCache
from .meshlets import (
    MeshletCache,
    conservative_meshlet_selection,
    selected_face_arrays,
)
from .models import Camera
from .profiling import StageProfiler
from .roi import camera_for_roi

# Module parameters. Explicit configuration overrides take precedence.
MESHLET_RENDERER_DEFAULT_TARGET_POOL_SIZE = 3
MESHLET_RENDERER_DEFAULT_NEAR = 0.05
MESHLET_RENDERER_DEFAULT_FAR = 500.0
MESHLET_RENDERER_DEFAULT_DISTORTION_SAFETY = 4.0
MESHLET_RENDERER_DEFAULT_SUPERSAMPLE_FACTOR = 1
MESHLET_RENDERER_DEFAULT_RESERVE = 12
MESHLET_RENDERER_DEFAULT_RESERVE_2 = 4
MESHLET_RENDERER_DEFAULT_RESERVE_3 = 20
MESHLET_RENDERER_DEFAULT_RESERVE_4 = 3



_MESHLET_GEOMETRY_SHADER = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
layout(std430, binding=0) readonly buffer OriginalFaceIds { uint original_face_ids[]; };
in vec3 v_position[];
in vec3 v_camera_position[];
in float v_depth[];
out vec3 g_barycentric;
out vec3 g_camera_position;
out float g_depth;
flat out vec3 g_normal;
flat out uint g_primitive_id;
void main() {
    vec3 n = normalize(cross(v_position[1]-v_position[0], v_position[2]-v_position[0]));
    uint original_id = original_face_ids[gl_PrimitiveIDIn];
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        g_barycentric = vec3(i==0, i==1, i==2);
        g_camera_position = v_camera_position[i];
        g_depth = v_depth[i];
        g_normal = n;
        g_primitive_id = original_id + 1u;
        EmitVertex();
    }
    EndPrimitive();
}
"""


@dataclass
class _ReadbackSlot:
    depth_value: Any
    primitive: Any
    barycentric: Any
    normal: Any

    def release(self) -> None:
        self.depth_value.release()
        self.primitive.release()
        self.barycentric.release()
        self.normal.release()


@dataclass
class _Targets:
    framebuffer: Any
    depth_attachment: Any
    depth_value: Any
    primitive: Any
    barycentric: Any
    normal: Any
    readback_slots: tuple[_ReadbackSlot, _ReadbackSlot]
    next_readback_slot: int = 0

    def release(self) -> None:
        self.framebuffer.release()
        self.depth_attachment.release()
        self.depth_value.release()
        self.primitive.release()
        self.barycentric.release()
        self.normal.release()
        for slot in self.readback_slots:
            slot.release()


class MeshletGBufferRenderer:
    """ROI G-buffer renderer that submits only conservative spatial meshlets."""

    def __init__(self, mesh: MeshCache, meshlets: MeshletCache, *, target_pool_size: int = MESHLET_RENDERER_DEFAULT_TARGET_POOL_SIZE):
        try:
            import moderngl
        except ImportError as exc:
            raise RendererUnavailable("ModernGL is not installed") from exc
        try:
            self.ctx = moderngl.create_standalone_context(require=430)
        except Exception as exc:
            raise RendererUnavailable(f"cannot create OpenGL 4.3 context: {exc}") from exc
        self.moderngl = moderngl
        self.mesh = mesh
        # These four arrays are accessed as thousands of small slices for
        # every ROI.  Keeping them as disk-backed memmaps makes otherwise
        # sub-second renders vulnerable to multi-second random-page stalls.
        # They total about 77 MB for BR-05 and are immutable scientific input.
        self.meshlets = replace(
            meshlets,
            ordered_faces=np.array(meshlets.ordered_faces, copy=True),
            original_face_ids=np.array(meshlets.original_face_ids, copy=True),
            offsets=np.array(meshlets.offsets, copy=True),
            counts=np.array(meshlets.counts, copy=True),
        )
        self.target_pool_size = max(1, int(target_pool_size))
        self.program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_MESHLET_GEOMETRY_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )
        self.position_buffer = self.ctx.buffer(
            np.ascontiguousarray(mesh.positions, dtype=np.float32).tobytes()
        )
        self.index_buffer = self.ctx.buffer(reserve=MESHLET_RENDERER_DEFAULT_RESERVE)
        self.face_id_buffer = self.ctx.buffer(reserve=MESHLET_RENDERER_DEFAULT_RESERVE_2)
        self.indirect_buffer = self.ctx.buffer(reserve=MESHLET_RENDERER_DEFAULT_RESERVE_3)
        self.face_id_buffer.bind_to_storage_buffer(0)
        self.vao = self.ctx.vertex_array(
            self.program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=self.index_buffer,
            index_element_size=4,
        )
        self.targets: OrderedDict[tuple[int, int], _Targets] = OrderedDict()

    def _set_uniforms(self, camera: Camera, near: float, far: float) -> None:
        values = {
            "camera_center_local": tuple((camera.center_world - self.mesh.origin_world).astype(float)),
            "fx": camera.fx,
            "fy": camera.fy,
            "cx": camera.cx,
            "cy": camera.cy,
            "skew": camera.skew,
            "k1": camera.k1,
            "k2": camera.k2,
            "k3": camera.k3,
            "k4": camera.k4,
            "t1": camera.t1,
            "t2": camera.t2,
            "image_width": float(camera.width),
            "image_height": float(camera.height),
            "near_plane": near,
            "far_plane": far,
            "maximum_normalized_radius": maximum_valid_normalized_radius(camera),
        }
        for name, value in values.items():
            self.program[name].value = value
        self.program["world_to_camera_rotation"].write(
            np.asarray(camera.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )

    def _targets(self, width: int, height: int) -> _Targets:
        key = (width, height)
        existing = self.targets.pop(key, None)
        if existing is not None:
            self.targets[key] = existing
            return existing
        depth_value = self.ctx.texture(key, 1, dtype="f4")
        primitive = self.ctx.texture(key, 1, dtype="u4")
        barycentric = self.ctx.texture(key, 3, dtype="f4")
        normal = self.ctx.texture(key, 3, dtype="f4")
        depth_attachment = self.ctx.depth_texture(key)
        framebuffer = self.ctx.framebuffer(
            color_attachments=[depth_value, primitive, barycentric, normal],
            depth_attachment=depth_attachment,
        )
        pixels = width * height
        readback_slots = tuple(
            _ReadbackSlot(
                depth_value=self.ctx.buffer(reserve=pixels * MESHLET_RENDERER_DEFAULT_RESERVE_2),
                primitive=self.ctx.buffer(reserve=pixels * MESHLET_RENDERER_DEFAULT_RESERVE_2),
                barycentric=self.ctx.buffer(reserve=pixels * MESHLET_RENDERER_DEFAULT_RESERVE_4 * MESHLET_RENDERER_DEFAULT_RESERVE_2),
                normal=self.ctx.buffer(reserve=pixels * MESHLET_RENDERER_DEFAULT_RESERVE_4 * MESHLET_RENDERER_DEFAULT_RESERVE_2),
            )
            for _ in range(2)
        )
        result = _Targets(
            framebuffer,
            depth_attachment,
            depth_value,
            primitive,
            barycentric,
            normal,
            readback_slots,  # type: ignore[arg-type]
        )
        self.targets[key] = result
        while len(self.targets) > self.target_pool_size:
            _, removed = self.targets.popitem(last=False)
            removed.release()
        return result

    def render_roi(
        self,
        camera: Camera,
        roi_xyxy: tuple[int, int, int, int],
        *,
        near: float = MESHLET_RENDERER_DEFAULT_NEAR,
        far: float = MESHLET_RENDERER_DEFAULT_FAR,
        distortion_safety: float = MESHLET_RENDERER_DEFAULT_DISTORTION_SAFETY,
        supersample_factor: int = MESHLET_RENDERER_DEFAULT_SUPERSAMPLE_FACTOR,
        profiler: StageProfiler | None = None,
    ) -> tuple[GBuffer, dict[str, int]]:
        profile = profiler or StageProfiler()
        with profile.measure("meshlet_culling"):
            selected = conservative_meshlet_selection(
                self.meshlets,
                self.mesh.origin_world,
                camera,
                roi_xyxy=roi_xyxy,
                near_m=near,
                far_m=far,
                distortion_safety=distortion_safety,
            )
            faces, face_ids = selected_face_arrays(self.meshlets, selected)
        tiled = camera_for_roi(camera, roi_xyxy)
        if supersample_factor < 1:
            raise ValueError("supersample_factor must be at least one")
        if supersample_factor != 1:
            factor = int(supersample_factor)
            tiled = replace(
                tiled,
                width=tiled.width * factor,
                height=tiled.height * factor,
                fx=tiled.fx * factor,
                fy=tiled.fy * factor,
                cx=tiled.cx * factor,
                cy=tiled.cy * factor,
                skew=tiled.skew * factor,
            )
        target = self._targets(tiled.width, tiled.height)
        with profile.measure("meshlet_upload"):
            index_bytes = faces.tobytes()
            face_bytes = face_ids.tobytes()
            self.index_buffer.orphan(max(12, len(index_bytes)))
            self.face_id_buffer.orphan(max(4, len(face_bytes)))
            if index_bytes:
                self.index_buffer.write(index_bytes)
                self.face_id_buffer.write(face_bytes)
                self.indirect_buffer.write(
                    np.asarray([faces.size, 1, 0, 0, 0], dtype=np.uint32).tobytes()
                )
            self.face_id_buffer.bind_to_storage_buffer(0)
        with profile.measure("gpu_gbuffer_render"):
            target.framebuffer.use()
            target.framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self.ctx.enable(self.moderngl.DEPTH_TEST)
            self._set_uniforms(tiled, near, far)
            if len(faces):
                self.vao.render_indirect(
                    self.indirect_buffer, mode=self.moderngl.TRIANGLES, count=1
                )
        slot_index = target.next_readback_slot
        target.next_readback_slot = (slot_index + 1) % len(target.readback_slots)
        slot = target.readback_slots[slot_index]

        def read(buffer: Any, channels: int, dtype: str) -> np.ndarray:
            raw = buffer.read()
            shape = (
                (tiled.height, tiled.width, channels)
                if channels > 1
                else (tiled.height, tiled.width)
            )
            return np.flipud(np.frombuffer(raw, dtype=dtype).reshape(shape)).copy()

        with profile.measure("gpu_gbuffer_readback"):
            # Queue every attachment transfer before synchronizing on CPU reads.  Two
            # persistent slots avoid reallocating PBO storage and let the driver
            # overlap the next transfer with host-side analysis of the previous ROI.
            target.depth_value.read_into(slot.depth_value, alignment=1)
            target.primitive.read_into(slot.primitive, alignment=1)
            target.barycentric.read_into(slot.barycentric, alignment=1)
            target.normal.read_into(slot.normal, alignment=1)
            result = GBuffer(
                linear_depth=read(slot.depth_value, 1, "<f4"),
                primitive_id=read(slot.primitive, 1, "<u4"),
                barycentric=read(slot.barycentric, 3, "<f4"),
                world_normal=read(slot.normal, 3, "<f4"),
            )
        return result, {
            "selected_meshlet_count": int(len(selected)),
            "selected_face_count": int(len(faces)),
            "supersample_factor": int(supersample_factor),
            "readback_slot": slot_index,
        }

    def release(self) -> None:
        for target in self.targets.values():
            target.release()
        self.targets.clear()
        self.vao.release()
        self.indirect_buffer.release()
        self.face_id_buffer.release()
        self.index_buffer.release()
        self.position_buffer.release()
        self.program.release()
        self.ctx.release()
