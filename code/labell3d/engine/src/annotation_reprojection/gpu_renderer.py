from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera import maximum_valid_normalized_radius
from .models import Camera

# Module parameters. Explicit configuration overrides take precedence.
GPU_RENDERER_DEFAULT_NEAR = 0.05
GPU_RENDERER_DEFAULT_FAR = 500.0



class RendererUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class GBuffer:
    linear_depth: np.ndarray
    primitive_id: np.ndarray
    barycentric: np.ndarray
    world_normal: np.ndarray


PROJECTIVE_DEPTH_EPSILON = 1e-10

_VERTEX_SHADER = r"""
#version 430
in vec3 in_position;
uniform mat3 world_to_camera_rotation;
uniform vec3 camera_center_local;
uniform float fx; uniform float fy; uniform float cx; uniform float cy; uniform float skew;
uniform float k1; uniform float k2; uniform float k3; uniform float k4;
uniform float t1; uniform float t2;
uniform float image_width; uniform float image_height;
uniform float near_plane; uniform float far_plane;
out vec3 v_position;
out vec3 v_camera_position;
out float v_depth;
void main() {
    vec3 c = world_to_camera_rotation * (in_position - camera_center_local);
    float inv_z = 1.0 / max(c.z, 1e-10);
    float x = c.x * inv_z;
    float y = c.y * inv_z;
    float r2 = x*x + y*y;
    float radial = 1.0 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2 + k4*r2*r2*r2*r2;
    float xd = x*radial + 2.0*t1*x*y + t2*(r2 + 2.0*x*x);
    float yd = y*radial + t1*(r2 + 2.0*y*y) + 2.0*t2*x*y;
    float u = fx*xd + skew*yd + cx;
    float v = fy*yd + cy;
    float ndc_x = 2.0*u/image_width - 1.0;
    float ndc_y = 1.0 - 2.0*v/image_height;
    float ndc_z = (far_plane + near_plane)/(far_plane-near_plane)
                - (2.0*far_plane*near_plane)/(max(c.z, 1e-10)*(far_plane-near_plane));
    gl_Position = vec4(ndc_x*c.z, ndc_y*c.z, ndc_z*c.z, c.z);
    v_position = in_position;
    v_camera_position = c;
    v_depth = c.z;
}
""".replace("1e-10", str(PROJECTIVE_DEPTH_EPSILON))

_GEOMETRY_SHADER = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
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
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        g_barycentric = vec3(i==0, i==1, i==2);
        g_camera_position = v_camera_position[i];
        g_depth = v_depth[i];
        g_normal = n;
        g_primitive_id = uint(gl_PrimitiveIDIn) + 1u;
        EmitVertex();
    }
    EndPrimitive();
}
"""

_FRAGMENT_SHADER = r"""
#version 430
in vec3 g_barycentric;
in vec3 g_camera_position;
in float g_depth;
flat in vec3 g_normal;
flat in uint g_primitive_id;
layout(location=0) out float out_depth;
layout(location=1) out uint out_primitive;
layout(location=2) out vec3 out_barycentric;
layout(location=3) out vec3 out_normal;
uniform float near_plane;
uniform float maximum_normalized_radius;
void main() {
    if (g_camera_position.z <= near_plane) discard;
    vec2 normalized = g_camera_position.xy/g_camera_position.z;
    if (dot(normalized, normalized) > maximum_normalized_radius*maximum_normalized_radius) discard;
    out_depth = g_depth;
    out_primitive = g_primitive_id;
    out_barycentric = g_barycentric;
    out_normal = g_normal;
}
"""


class ModernGLGBufferRenderer:
    """Offscreen distorted-camera G-buffer renderer.

    Primitive IDs are stored as face_id + 1; zero always means background.
    Positions are expected in mesh-cache local coordinates.
    """

    def __init__(self, positions: np.ndarray, faces: np.ndarray, origin_world: np.ndarray):
        try:
            import moderngl
        except ImportError as exc:
            raise RendererUnavailable("ModernGL is not installed") from exc
        try:
            self.ctx = moderngl.create_standalone_context(require=430)
        except Exception as exc:
            raise RendererUnavailable(f"cannot create OpenGL 4.3 context: {exc}") from exc
        self._moderngl = moderngl
        self.origin_world = np.asarray(origin_world, dtype=np.float64)
        self.program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_GEOMETRY_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )
        position_data = np.ascontiguousarray(positions, dtype=np.float32)
        face_data = np.ascontiguousarray(faces, dtype=np.uint32)
        self.position_buffer = self.ctx.buffer(position_data.tobytes())
        self.index_buffer = self.ctx.buffer(face_data.tobytes())
        self.vao = self.ctx.vertex_array(
            self.program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=self.index_buffer,
            index_element_size=4,
        )

    def _set_uniforms(self, camera: Camera, near: float, far: float) -> None:
        values: dict[str, Any] = {
            "camera_center_local": tuple((camera.center_world - self.origin_world).astype(float)),
            "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
            "skew": camera.skew, "k1": camera.k1, "k2": camera.k2,
            "k3": camera.k3, "k4": camera.k4, "t1": camera.t1, "t2": camera.t2,
            "image_width": float(camera.width), "image_height": float(camera.height),
            "near_plane": near, "far_plane": far,
            "maximum_normalized_radius": maximum_valid_normalized_radius(camera),
        }
        for name, value in values.items():
            self.program[name].value = value
        self.program["world_to_camera_rotation"].write(
            np.asarray(camera.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )

    def render(self, camera: Camera, *, near: float = GPU_RENDERER_DEFAULT_NEAR, far: float = GPU_RENDERER_DEFAULT_FAR) -> GBuffer:
        ctx = self.ctx
        depth_value = ctx.texture((camera.width, camera.height), 1, dtype="f4")
        primitive = ctx.texture((camera.width, camera.height), 1, dtype="u4")
        barycentric = ctx.texture((camera.width, camera.height), 3, dtype="f4")
        normal = ctx.texture((camera.width, camera.height), 3, dtype="f4")
        depth_attachment = ctx.depth_texture((camera.width, camera.height))
        framebuffer = ctx.framebuffer(
            color_attachments=[depth_value, primitive, barycentric, normal],
            depth_attachment=depth_attachment,
        )
        try:
            framebuffer.use()
            framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            ctx.enable(self._moderngl.DEPTH_TEST)
            self._set_uniforms(camera, near, far)
            self.vao.render(mode=self._moderngl.TRIANGLES)
            ctx.finish()

            def read(texture: Any, channels: int, dtype: str) -> np.ndarray:
                raw = texture.read(alignment=1)
                shape = (camera.height, camera.width, channels) if channels > 1 else (camera.height, camera.width)
                return np.flipud(np.frombuffer(raw, dtype=dtype).reshape(shape)).copy()

            return GBuffer(
                linear_depth=read(depth_value, 1, "<f4"),
                primitive_id=read(primitive, 1, "<u4"),
                barycentric=read(barycentric, 3, "<f4"),
                world_normal=read(normal, 3, "<f4"),
            )
        finally:
            framebuffer.release()
            depth_attachment.release()
            depth_value.release()
            primitive.release()
            barycentric.release()
            normal.release()

    def release(self) -> None:
        self.vao.release()
        self.index_buffer.release()
        self.position_buffer.release()
        self.program.release()
        self.ctx.release()
