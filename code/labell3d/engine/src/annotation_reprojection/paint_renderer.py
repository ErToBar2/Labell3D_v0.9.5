from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .gpu_renderer import (
    RendererUnavailable,
    _FRAGMENT_SHADER,
    _GEOMETRY_SHADER,
    _VERTEX_SHADER,
)
from .camera import maximum_valid_normalized_radius
from .models import Camera, SurfacePaintFragment
from .surface_paint import fragment_world_vertices, triangulate_fragment

# Module parameters. Explicit configuration overrides take precedence.
PAINT_RENDERER_DEFAULT_SCALE = 1.0
PAINT_RENDERER_DEFAULT_NEAR = 0.05
PAINT_RENDERER_DEFAULT_FAR = 500.0
PAINT_RENDERER_DEFAULT_DEPTH_TOLERANCE_M = 0.02
PAINT_RENDERER_DEFAULT_SHARED_EDGE_DEPTH_TOLERANCE_M = 0.001



_PAINT_VERTEX_SHADER = _VERTEX_SHADER.replace(
    "in vec3 in_position;",
    "in vec3 in_position;\nin vec2 in_metadata;\nflat out uint v_region_id;\nflat out uint v_face_id;",
).replace(
    "v_depth = c.z;",
    "v_depth = c.z;\n    v_region_id = uint(round(in_metadata.x));\n    v_face_id = uint(round(in_metadata.y));",
)

_PAINT_GEOMETRY_SHADER = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
in vec3 v_position[];
in vec3 v_camera_position[];
in float v_depth[];
flat in uint v_region_id[];
flat in uint v_face_id[];
uniform vec3 camera_center_local;
out float g_depth;
out vec3 g_camera_position;
flat out uint g_region_id;
flat out uint g_face_id;
flat out float g_incidence;
flat out vec3 g_world_normal;
void main() {
    vec3 normal = normalize(cross(v_position[1]-v_position[0], v_position[2]-v_position[0]));
    vec3 center_point = (v_position[0]+v_position[1]+v_position[2])/3.0;
    float incidence = abs(dot(normal, normalize(camera_center_local-center_point)));
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        g_depth = v_depth[i];
        g_camera_position = v_camera_position[i];
        g_region_id = v_region_id[0];
        g_face_id = v_face_id[0];
        g_incidence = incidence;
        g_world_normal = normal;
        EmitVertex();
    }
    EndPrimitive();
}
"""

_PAINT_FRAGMENT_SHADER = r"""
#version 430
in float g_depth;
in vec3 g_camera_position;
flat in uint g_region_id;
flat in uint g_face_id;
flat in float g_incidence;
flat in vec3 g_world_normal;
uniform sampler2D bridge_depth;
uniform usampler2D bridge_primitive;
uniform float depth_tolerance_m;
uniform float shared_edge_depth_tolerance_m;
uniform int check_visibility;
uniform float near_plane;
uniform float maximum_normalized_radius;
layout(location=0) out uint out_region;
layout(location=1) out float out_incidence;
layout(location=2) out vec3 out_world_normal;
void main() {
    if (g_camera_position.z <= near_plane) {
        discard;
    }
    vec2 normalized = g_camera_position.xy/g_camera_position.z;
    if (dot(normalized, normalized) > maximum_normalized_radius*maximum_normalized_radius) {
        discard;
    }
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float scene_depth = texelFetch(bridge_depth, pixel, 0).r;
    uint scene_primitive = texelFetch(bridge_primitive, pixel, 0).r;
    if (check_visibility != 0) {
        float depth_error = abs(scene_depth-g_depth);
        bool same_face_visible = scene_primitive == g_face_id + 1u && depth_error <= depth_tolerance_m;
        bool shared_edge_visible = scene_primitive != 0u && depth_error <= shared_edge_depth_tolerance_m;
        if (!same_face_visible && !shared_edge_visible) {
            discard;
        }
    }
    out_region = g_region_id;
    out_incidence = g_incidence;
    out_world_normal = g_world_normal;
}
"""


@dataclass(frozen=True)
class PaintBatch:
    vertices_local: np.ndarray
    metadata: np.ndarray
    region_ids: dict[str, int]

    @classmethod
    def from_fragments(
        cls,
        fragments: tuple[SurfacePaintFragment, ...],
        positions_local: np.ndarray,
        origin_world: np.ndarray,
        region_aliases: dict[str, str] | None = None,
    ) -> "PaintBatch":
        aliases = region_aliases or {fragment.region_id: fragment.region_id for fragment in fragments}
        region_names = sorted({aliases[fragment.region_id] for fragment in fragments})
        region_ids = {name: index + 1 for index, name in enumerate(region_names)}
        vertices: list[np.ndarray] = []
        metadata: list[tuple[float, float]] = []
        origin = np.asarray(origin_world, dtype=np.float64)
        for fragment in fragments:
            triangle_local = np.asarray(positions_local[list(fragment.vertex_ids)], dtype=np.float64)
            triangle_world = triangle_local + origin
            polygon_world = fragment_world_vertices(fragment, triangle_world)
            polygon_local = polygon_world - origin
            for first, second, third in triangulate_fragment(fragment):
                for index in (first, second, third):
                    vertices.append(polygon_local[index])
                    metadata.append((float(region_ids[aliases[fragment.region_id]]), float(fragment.face_id)))
        return cls(
            vertices_local=np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
            metadata=np.asarray(metadata, dtype=np.float32).reshape(-1, 2),
            region_ids=region_ids,
        )


@dataclass(frozen=True)
class PaintRender:
    region_id: np.ndarray
    projected_region_id: np.ndarray
    incidence: np.ndarray
    world_normal: np.ndarray
    numeric_region_ids: dict[str, int]


class ModernGLImageCentricRenderer:
    """Renders the bridge and every surface-paint region once per camera."""

    def __init__(
        self,
        positions_local: np.ndarray,
        faces: np.ndarray,
        origin_world: np.ndarray,
        paint: PaintBatch,
    ):
        try:
            import moderngl
        except ImportError as exc:
            raise RendererUnavailable("ModernGL is not installed") from exc
        try:
            self.ctx = moderngl.create_standalone_context(require=430)
        except Exception as exc:
            raise RendererUnavailable(f"cannot create OpenGL 4.3 context: {exc}") from exc
        self.moderngl = moderngl
        self.origin_world = np.asarray(origin_world, dtype=np.float64)
        self.bridge_program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_GEOMETRY_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )
        self.paint_program = self.ctx.program(
            vertex_shader=_PAINT_VERTEX_SHADER,
            geometry_shader=_PAINT_GEOMETRY_SHADER,
            fragment_shader=_PAINT_FRAGMENT_SHADER,
        )
        self.position_buffer = self.ctx.buffer(np.ascontiguousarray(positions_local, dtype=np.float32).tobytes())
        self.index_buffer = self.ctx.buffer(np.ascontiguousarray(faces, dtype=np.uint32).tobytes())
        self.bridge_vao = self.ctx.vertex_array(
            self.bridge_program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=self.index_buffer,
            index_element_size=4,
        )
        interleaved = np.column_stack((paint.vertices_local, paint.metadata)).astype(np.float32)
        self.paint_buffer = self.ctx.buffer(interleaved.tobytes())
        self.paint_vao = self.ctx.vertex_array(
            self.paint_program,
            [(self.paint_buffer, "3f 2f", "in_position", "in_metadata")],
        )
        self.region_ids = paint.region_ids

    def _set_uniforms(self, program: object, camera: Camera, near: float, far: float) -> None:
        values = {
            "camera_center_local": tuple((camera.center_world - self.origin_world).astype(float)),
            "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
            "skew": camera.skew, "k1": camera.k1, "k2": camera.k2,
            "k3": camera.k3, "k4": camera.k4, "t1": camera.t1, "t2": camera.t2,
            "image_width": float(camera.width), "image_height": float(camera.height),
            "near_plane": near, "far_plane": far,
            "maximum_normalized_radius": maximum_valid_normalized_radius(camera),
        }
        for name, value in values.items():
            program[name].value = value  # type: ignore[index]
        program["world_to_camera_rotation"].write(  # type: ignore[index]
            np.asarray(camera.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )

    def render(
        self,
        camera: Camera,
        *,
        scale: float = PAINT_RENDERER_DEFAULT_SCALE,
        near: float = PAINT_RENDERER_DEFAULT_NEAR,
        far: float = PAINT_RENDERER_DEFAULT_FAR,
        depth_tolerance_m: float = PAINT_RENDERER_DEFAULT_DEPTH_TOLERANCE_M,
        shared_edge_depth_tolerance_m: float = PAINT_RENDERER_DEFAULT_SHARED_EDGE_DEPTH_TOLERANCE_M,
    ) -> PaintRender:
        if not (0 < scale <= 1.0):
            raise ValueError("render scale must be in (0, 1]")
        width = max(1, int(round(camera.width * scale)))
        height = max(1, int(round(camera.height * scale)))
        scaled = replace(
            camera,
            width=width,
            height=height,
            fx=camera.fx * scale,
            fy=camera.fy * scale,
            cx=camera.cx * scale,
            cy=camera.cy * scale,
            skew=camera.skew * scale,
        )
        bridge_depth = self.ctx.texture((width, height), 1, dtype="f4")
        bridge_primitive = self.ctx.texture((width, height), 1, dtype="u4")
        unused_bary = self.ctx.texture((width, height), 3, dtype="f4")
        unused_normal = self.ctx.texture((width, height), 3, dtype="f4")
        depth_attachment = self.ctx.depth_texture((width, height))
        bridge_fbo = self.ctx.framebuffer(
            color_attachments=[bridge_depth, bridge_primitive, unused_bary, unused_normal],
            depth_attachment=depth_attachment,
        )
        region_texture = self.ctx.texture((width, height), 1, dtype="u4")
        incidence_texture = self.ctx.texture((width, height), 1, dtype="f4")
        normal_texture = self.ctx.texture((width, height), 3, dtype="f2")
        paint_fbo = self.ctx.framebuffer(
            color_attachments=[region_texture, incidence_texture, normal_texture]
        )
        projected_texture = self.ctx.texture((width, height), 1, dtype="u4")
        projected_incidence = self.ctx.texture((width, height), 1, dtype="f4")
        projected_normal = self.ctx.texture((width, height), 3, dtype="f2")
        projected_fbo = self.ctx.framebuffer(
            color_attachments=[projected_texture, projected_incidence, projected_normal]
        )
        try:
            bridge_fbo.use()
            bridge_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self.ctx.enable(self.moderngl.DEPTH_TEST)
            self._set_uniforms(self.bridge_program, scaled, near, far)
            self.bridge_vao.render(mode=self.moderngl.TRIANGLES)

            paint_fbo.use()
            paint_fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.ctx.disable(self.moderngl.DEPTH_TEST)
            self._set_uniforms(self.paint_program, scaled, near, far)
            bridge_depth.use(location=0)
            bridge_primitive.use(location=1)
            self.paint_program["bridge_depth"].value = 0
            self.paint_program["bridge_primitive"].value = 1
            self.paint_program["depth_tolerance_m"].value = depth_tolerance_m
            self.paint_program["shared_edge_depth_tolerance_m"].value = shared_edge_depth_tolerance_m
            self.paint_program["check_visibility"].value = 1
            self.paint_vao.render(mode=self.moderngl.TRIANGLES)

            projected_fbo.use()
            projected_fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.paint_program["check_visibility"].value = 0
            self.paint_vao.render(mode=self.moderngl.TRIANGLES)
            self.ctx.finish()
            raw = region_texture.read(alignment=1)
            values = np.flipud(np.frombuffer(raw, dtype="<u4").reshape(height, width)).copy()
            projected_values = np.flipud(
                np.frombuffer(projected_texture.read(alignment=1), dtype="<u4").reshape(height, width)
            ).copy()
            incidence_values = np.flipud(
                np.frombuffer(incidence_texture.read(alignment=1), dtype="<f4").reshape(height, width)
            ).copy()
            normal_values = np.flipud(
                np.frombuffer(normal_texture.read(alignment=1), dtype="<f2").reshape(height, width, 3)
            ).astype(np.float32)
            return PaintRender(
                region_id=values,
                projected_region_id=projected_values,
                incidence=incidence_values,
                world_normal=normal_values,
                numeric_region_ids=dict(self.region_ids),
            )
        finally:
            bridge_fbo.release(); paint_fbo.release(); projected_fbo.release(); depth_attachment.release()
            bridge_depth.release(); bridge_primitive.release(); unused_bary.release(); unused_normal.release()
            region_texture.release(); incidence_texture.release(); normal_texture.release()
            projected_texture.release(); projected_incidence.release(); projected_normal.release()

    def release(self) -> None:
        self.bridge_vao.release(); self.paint_vao.release()
        self.position_buffer.release(); self.index_buffer.release(); self.paint_buffer.release()
        self.bridge_program.release(); self.paint_program.release(); self.ctx.release()
