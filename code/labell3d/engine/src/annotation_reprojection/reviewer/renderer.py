from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .data import MeshData, PaintRegion, ViewerCamera
from .distortion import (
    camera_rays_for_pixels,
    warp_ideal_ids_to_distorted,
    warp_ideal_render_to_distorted,
)


class ViewerRendererError(RuntimeError):
    pass


@dataclass(frozen=True)
class OrbitView:
    target_local: np.ndarray
    yaw_degrees: float = 35.0
    pitch_degrees: float = -25.0
    distance: float = 80.0


@dataclass(frozen=True)
class RenderedFrame:
    rgba: np.ndarray
    camera: ViewerCamera
    depth_buffer: np.ndarray
    region_index: np.ndarray
    face_id: np.ndarray
    near: float
    far: float


_VERTEX_SHADER = r"""
#version 330
in vec3 in_position;
uniform mat3 target_rotation;
uniform vec3 target_center_local;
uniform float fx; uniform float fy; uniform float cx; uniform float cy; uniform float skew;
uniform float image_width; uniform float image_height;
uniform float near_plane; uniform float far_plane;
out vec3 vs_local_position;
out float vs_target_depth;
void main() {
    vec3 c = target_rotation * (in_position - target_center_local);
    float safe_z = max(c.z, 1e-8);
    float u = fx*(c.x/safe_z) + skew*(c.y/safe_z) + cx;
    float v = fy*(c.y/safe_z) + cy;
    float ndc_x = 2.0*u/image_width - 1.0;
    float ndc_y = 1.0 - 2.0*v/image_height;
    float ndc_z = (far_plane+near_plane)/(far_plane-near_plane)
                  - (2.0*far_plane*near_plane)/(safe_z*(far_plane-near_plane));
    gl_Position = vec4(ndc_x*c.z, ndc_y*c.z, ndc_z*c.z, c.z);
    vs_local_position = in_position;
    vs_target_depth = c.z;
}
"""


_GEOMETRY_SHADER = r"""
#version 330
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
in vec3 vs_local_position[];
in float vs_target_depth[];
out vec3 v_local_position;
out float v_target_depth;
flat out uint v_face_id;
uniform float near_plane;
void main() {
    // A few very large reconstruction triangles can straddle a camera and
    // rasterize across the image. They are not valid image evidence. Reject
    // only such near-plane crossings; ordinary holes and winding are kept.
    if (vs_target_depth[0] <= near_plane || vs_target_depth[1] <= near_plane
        || vs_target_depth[2] <= near_plane) return;
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        v_local_position = vs_local_position[i];
        v_target_depth = vs_target_depth[i];
        v_face_id = uint(gl_PrimitiveIDIn) + 1u;
        EmitVertex();
    }
    EndPrimitive();
}
"""


_BRIDGE_FRAGMENT_SHADER = r"""
#version 330
in vec3 v_local_position;
in float v_target_depth;
flat in uint v_face_id;
layout(location=0) out vec4 out_color;
layout(location=1) out uint out_face_id;
void main() {
    vec3 dx = dFdx(v_local_position);
    vec3 dy = dFdy(v_local_position);
    vec3 normal = normalize(cross(dx, dy));
    if (!gl_FrontFacing) normal = -normal;
    vec3 light = normalize(vec3(0.35, -0.45, 0.82));
    float shade = 0.48 + 0.42*abs(dot(normal, light));
    out_color = vec4(vec3(0.72, 0.75, 0.78)*shade, 1.0);
    out_face_id = v_face_id;
}
"""


_PAINT_FRAGMENT_SHADER = r"""
#version 330
#define MAX_POLYGON_VERTICES 64
in vec3 v_local_position;
in float v_target_depth;
layout(location=0) out vec4 out_color;
layout(location=1) out uint out_region_index;
uniform mat3 source_rotation;
uniform vec3 source_center_local;
uniform float source_fx; uniform float source_fy;
uniform float source_cx; uniform float source_cy; uniform float source_skew;
uniform float source_width; uniform float source_height;
uniform float source_k1; uniform float source_k2; uniform float source_k3; uniform float source_k4;
uniform float source_t1; uniform float source_t2;
uniform int polygon_count;
uniform vec2 source_polygon[MAX_POLYGON_VERTICES];
uniform vec4 paint_color;
uniform uint paint_region_index;

bool inside_polygon(vec2 point) {
    bool inside = false;
    int previous = polygon_count - 1;
    for (int current=0; current<MAX_POLYGON_VERTICES; ++current) {
        if (current >= polygon_count) break;
        vec2 a = source_polygon[current];
        vec2 b = source_polygon[previous];
        bool crosses = ((a.y > point.y) != (b.y > point.y));
        float denominator = b.y - a.y;
        float x_cross = (b.x-a.x)*(point.y-a.y)/(abs(denominator) < 1e-12 ? 1e-12 : denominator) + a.x;
        if (crosses && point.x < x_cross) inside = !inside;
        previous = current;
    }
    return inside;
}

void main() {
    vec3 c = source_rotation * (v_local_position - source_center_local);
    if (c.z <= 1e-8) discard;
    float x = c.x/c.z;
    float y = c.y/c.z;
    float r2 = x*x + y*y;
    float radial = 1.0 + source_k1*r2 + source_k2*r2*r2
                 + source_k3*r2*r2*r2 + source_k4*r2*r2*r2*r2;
    float xd = x*radial + 2.0*source_t1*x*y + source_t2*(r2 + 2.0*x*x);
    float yd = y*radial + source_t1*(r2 + 2.0*y*y) + 2.0*source_t2*x*y;
    float u = source_fx*xd + source_skew*yd + source_cx;
    float v = source_fy*yd + source_cy;
    vec2 normalized_pixel = vec2(u/source_width, v/source_height);
    if (!inside_polygon(normalized_pixel)) discard;
    out_color = paint_color;
    out_region_index = paint_region_index;
}
"""


_POINT_VERTEX_SHADER = r"""
#version 330
in vec3 in_position;
uniform mat3 target_rotation;
uniform vec3 target_center_local;
uniform float fx; uniform float fy; uniform float cx; uniform float cy; uniform float skew;
uniform float image_width; uniform float image_height;
uniform float near_plane; uniform float far_plane;
uniform float point_size;
void main() {
    vec3 c = target_rotation * (in_position - target_center_local);
    float safe_z = max(c.z, 1e-8);
    float u = fx*(c.x/safe_z) + skew*(c.y/safe_z) + cx;
    float v = fy*(c.y/safe_z) + cy;
    float ndc_x = 2.0*u/image_width - 1.0;
    float ndc_y = 1.0 - 2.0*v/image_height;
    float ndc_z = (far_plane+near_plane)/(far_plane-near_plane)
                  - (2.0*far_plane*near_plane)/(safe_z*(far_plane-near_plane));
    gl_Position = vec4(ndc_x*c.z, ndc_y*c.z, ndc_z*c.z, c.z);
    gl_PointSize = point_size;
}
"""


_FLAT_FRAGMENT_SHADER = r"""
#version 330
uniform vec4 color;
out vec4 out_color;
void main() { out_color = color; }
"""


def _rotation_for_orbit(view: OrbitView) -> tuple[np.ndarray, np.ndarray]:
    yaw = np.deg2rad(view.yaw_degrees)
    pitch = np.deg2rad(view.pitch_degrees)
    direction = np.asarray([
        np.cos(pitch)*np.cos(yaw),
        np.cos(pitch)*np.sin(yaw),
        np.sin(pitch),
    ])
    eye = np.asarray(view.target_local, dtype=np.float64) - direction*view.distance
    forward = direction / np.linalg.norm(direction)
    reference_up = np.asarray([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, reference_up))) > 0.98:
        reference_up = np.asarray([0.0, 1.0, 0.0])
    right = np.cross(forward, reference_up)
    right /= np.linalg.norm(right)
    down = -np.cross(right, forward)
    down /= np.linalg.norm(down)
    return eye, np.vstack((right, down, forward))


def orbit_camera(view: OrbitView, width: int, height: int, origin_world: np.ndarray) -> ViewerCamera:
    center_local, rotation = _rotation_for_orbit(view)
    focal = 0.95*min(width, height)
    return ViewerCamera(
        camera_id="__free_orbit__",
        image_path=None,
        width=width,
        height=height,
        center_world=center_local + origin_world,
        world_to_camera_rotation=rotation,
        fx=focal, fy=focal, cx=width/2.0, cy=height/2.0, skew=0.0,
        k1=0.0, k2=0.0, k3=0.0, k4=0.0, t1=0.0, t2=0.0,
    )


class SurfacePaintRenderer:
    """Offscreen renderer; it never writes mesh, metadata, images, or checkpoints."""

    def __init__(
        self,
        mesh: MeshData,
        cameras: dict[str, ViewerCamera],
        regions: dict[str, PaintRegion],
    ) -> None:
        try:
            import moderngl
        except ImportError as exc:
            raise ViewerRendererError("ModernGL is not installed") from exc
        try:
            self.ctx = moderngl.create_standalone_context(require=330)
        except Exception as exc:
            raise ViewerRendererError(f"cannot create OpenGL context: {exc}") from exc
        self.moderngl = moderngl
        self.mesh = mesh
        self.cameras = cameras
        self.regions = regions
        self.region_ids = tuple(sorted(regions))
        self.region_to_index = {region_id: index+1 for index, region_id in enumerate(self.region_ids)}
        self.bridge_program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_GEOMETRY_SHADER,
            fragment_shader=_BRIDGE_FRAGMENT_SHADER,
        )
        self.paint_program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_GEOMETRY_SHADER,
            fragment_shader=_PAINT_FRAGMENT_SHADER,
        )
        self.point_program = self.ctx.program(
            vertex_shader=_POINT_VERTEX_SHADER,
            fragment_shader=_FLAT_FRAGMENT_SHADER,
        )
        position_data = np.asarray(mesh.positions, dtype=np.float32).tobytes(order="C")
        face_data = np.asarray(mesh.faces, dtype=np.uint32).tobytes(order="C")
        self.position_buffer = self.ctx.buffer(position_data)
        self.face_buffer = self.ctx.buffer(face_data)
        self.bridge_vao = self.ctx.vertex_array(
            self.bridge_program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=self.face_buffer,
            index_element_size=4,
        )
        # Image-only source records deliberately have no fabricated pose and
        # therefore must not appear as 3D camera dots or frusta.
        self.camera_ids = tuple(
            camera_id for camera_id, camera in cameras.items() if camera.calibrated
        )
        self.camera_centers_local = np.asarray(
            [cameras[camera_id].center_world - mesh.origin_world for camera_id in self.camera_ids],
            dtype=np.float64,
        )
        centers = np.asarray(
            self.camera_centers_local,
            dtype=np.float32,
        )
        self.camera_center_buffer = self.ctx.buffer(centers.tobytes())
        self.camera_center_vao = self.ctx.vertex_array(
            self.point_program,
            [(self.camera_center_buffer, "3f", "in_position")],
        )
        self.frustum_buffer = self.ctx.buffer(reserve=16*3*4)
        self.frustum_vao = self.ctx.vertex_array(
            self.point_program,
            [(self.frustum_buffer, "3f", "in_position")],
        )
        self._paint_resources: dict[tuple[str, str], tuple[object, object]] = {}
        self._framebuffer_size: tuple[int, int] | None = None
        self._color_texture = None
        self._depth_texture = None
        self._face_id_texture = None
        self._framebuffer = None
        self._paint_texture = None
        self._paint_depth_texture = None
        self._paint_id_texture = None
        self._paint_framebuffer = None

    def _framebuffer_for(self, width: int, height: int):
        if self._framebuffer_size == (width, height):
            return self._framebuffer
        for resource in (
            self._paint_framebuffer, self._paint_id_texture, self._paint_depth_texture,
            self._paint_texture, self._framebuffer, self._face_id_texture,
            self._depth_texture, self._color_texture,
        ):
            if resource is not None:
                resource.release()
        self._color_texture = self.ctx.texture((width, height), 4, dtype="f1")
        self._face_id_texture = self.ctx.texture((width, height), 1, dtype="u4")
        self._depth_texture = self.ctx.depth_texture((width, height))
        self._framebuffer = self.ctx.framebuffer(
            color_attachments=[self._color_texture, self._face_id_texture],
            depth_attachment=self._depth_texture,
        )
        self._paint_texture = self.ctx.texture((width, height), 4, dtype="f1")
        self._paint_id_texture = self.ctx.texture((width, height), 1, dtype="u4")
        self._paint_depth_texture = self.ctx.depth_texture((width, height))
        self._paint_framebuffer = self.ctx.framebuffer(
            color_attachments=[self._paint_texture, self._paint_id_texture],
            depth_attachment=self._paint_depth_texture,
        )
        self._framebuffer_size = (width, height)
        return self._framebuffer

    def _set_target_uniforms(self, program, camera: ViewerCamera, near: float, far: float) -> None:
        center_local = camera.center_world - self.mesh.origin_world
        values = {
            "target_center_local": tuple(center_local.astype(float)),
            "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
            "skew": camera.skew, "image_width": float(camera.width),
            "image_height": float(camera.height), "near_plane": near, "far_plane": far,
        }
        for name, value in values.items():
            program[name].value = value
        program["target_rotation"].write(
            np.asarray(camera.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )

    def _paint_vao(self, region: PaintRegion, *, diagnostic: bool = False):
        kind = "diagnostic" if diagnostic else "accepted"
        key = (region.region_id, kind)
        cached = self._paint_resources.get(key)
        if cached is not None:
            return cached[1]
        face_ids = region.diagnostic_face_ids if diagnostic else region.accepted_face_ids
        indices = np.asarray(self.mesh.faces[face_ids], dtype=np.uint32)
        index_buffer = self.ctx.buffer(indices.tobytes(order="C"))
        vao = self.ctx.vertex_array(
            self.paint_program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=index_buffer,
            index_element_size=4,
        )
        self._paint_resources[key] = (index_buffer, vao)
        return vao

    def _draw_paint(
        self,
        region: PaintRegion,
        color: tuple[float, float, float, float],
        *,
        diagnostic: bool = False,
    ) -> None:
        face_ids = region.diagnostic_face_ids if diagnostic else region.accepted_face_ids
        if not len(face_ids):
            return
        source = self.cameras[region.source_camera_id]
        program = self.paint_program
        program["source_center_local"].value = tuple(
            (source.center_world - self.mesh.origin_world).astype(float)
        )
        program["source_rotation"].write(
            np.asarray(source.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )
        values = {
            "source_fx": source.fx, "source_fy": source.fy,
            "source_cx": source.cx, "source_cy": source.cy, "source_skew": source.skew,
            "source_width": float(source.width), "source_height": float(source.height),
            "source_k1": source.k1, "source_k2": source.k2,
            "source_k3": source.k3, "source_k4": source.k4,
            "source_t1": source.t1, "source_t2": source.t2,
            "polygon_count": len(region.normalized_polygon), "paint_color": color,
        }
        for name, value in values.items():
            program[name].value = value
        program["paint_region_index"].value = self.region_to_index[region.region_id]
        padded = np.zeros((64, 2), dtype=np.float32)
        padded[:len(region.normalized_polygon)] = region.normalized_polygon
        program["source_polygon"].write(padded.tobytes())
        self._paint_vao(region, diagnostic=diagnostic).render(mode=self.moderngl.TRIANGLES)

    def render(
        self,
        camera: ViewerCamera,
        *,
        painted_region_ids: Iterable[str] = (),
        diagnostic_region_ids: Iterable[str] = (),
        selected_region_id: str | None = None,
        highlight_selected: bool = True,
        show_camera_centers: bool = False,
        camera_point_size: float = 3.0,
        highlight_camera: ViewerCamera | None = None,
        accepted_paint_verified: bool = True,
        apply_target_distortion: bool = True,
        near: float = 0.05,
        far: float = 1000.0,
    ) -> RenderedFrame:
        framebuffer = self._framebuffer_for(camera.width, camera.height)
        framebuffer.use()
        framebuffer.clear(0.035, 0.045, 0.055, 0.0, depth=1.0)
        self.ctx.enable(self.moderngl.DEPTH_TEST)
        # Photogrammetry meshes can contain locally reversed winding.  The
        # production G-buffer is intentionally double-sided, so the viewer is
        # too; back-face culling would create false holes and false occluders.
        self.ctx.disable(self.moderngl.CULL_FACE)
        self.ctx.depth_func = "<"
        self._set_target_uniforms(self.bridge_program, camera, near, far)
        self.bridge_vao.render(mode=self.moderngl.TRIANGLES)
        self._paint_framebuffer.use()
        self._paint_framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.ctx.enable(self.moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        self._set_target_uniforms(self.paint_program, camera, near, far)
        diagnostics = sorted(set(diagnostic_region_ids))
        for region_id in diagnostics:
            region = self.regions.get(region_id)
            if region is not None:
                self._draw_paint(region, (0.58, 0.18, 0.92, 0.72), diagnostic=True)
        # Accepted paint should replace purple diagnostics on coincident faces.
        self.ctx.depth_func = "<=" if diagnostics else "<"
        ordered = sorted(set(painted_region_ids))
        ordinary_paint_color = (
            (0.95, 0.12, 0.08, 1.0)
            if accepted_paint_verified
            else (1.0, 0.42, 0.04, 1.0)
        )
        for region_id in ordered:
            if highlight_selected and region_id == selected_region_id:
                continue
            region = self.regions.get(region_id)
            if region is not None:
                self._draw_paint(region, ordinary_paint_color)
        if (
            highlight_selected
            and selected_region_id in ordered
            and selected_region_id in self.regions
        ):
            self._draw_paint(self.regions[selected_region_id], (1.0, 0.82, 0.05, 1.0))
        if (
            highlight_selected
            and selected_region_id in diagnostics
            and selected_region_id in self.regions
        ):
            self._draw_paint(
                self.regions[selected_region_id],
                (1.0, 0.82, 0.05, 1.0),
                diagnostic=True,
            )
        if show_camera_centers:
            framebuffer.use()
            self.ctx.enable(self.moderngl.DEPTH_TEST)
            self.ctx.depth_func = "<="
            # Markers are visual/pickable overlays. Test against bridge depth,
            # but never replace the bridge depth used by the data inspector.
            self.ctx.depth_mask = False
            self._set_target_uniforms(self.point_program, camera, near, far)
            self.point_program["point_size"].value = float(camera_point_size)
            self.point_program["color"].value = (0.1, 0.85, 1.0, 1.0)
            self.camera_center_vao.render(mode=self.moderngl.POINTS)
            if highlight_camera is not None:
                frustum = self.selected_camera_frustum(highlight_camera)
                segments = np.asarray([
                    frustum[0], frustum[1], frustum[0], frustum[2],
                    frustum[0], frustum[3], frustum[0], frustum[4],
                    frustum[1], frustum[2], frustum[2], frustum[3],
                    frustum[3], frustum[4], frustum[4], frustum[1],
                ], dtype=np.float32)
                self.frustum_buffer.orphan(segments.nbytes)
                self.frustum_buffer.write(segments.tobytes())
                self.point_program["color"].value = (1.0, 0.82, 0.05, 1.0)
                self.frustum_vao.render(mode=self.moderngl.LINES)
                self.point_program["point_size"].value = float(camera_point_size)+4.0
                self.frustum_vao.render(mode=self.moderngl.POINTS, vertices=1)
            self.ctx.depth_mask = True
        self.ctx.finish()
        raw = self._color_texture.read(alignment=1)
        face_id_raw = self._face_id_texture.read(alignment=1)
        paint_raw = self._paint_texture.read(alignment=1)
        paint_id_raw = self._paint_id_texture.read(alignment=1)
        bridge_depth_raw = self._depth_texture.read(alignment=1)
        paint_depth_raw = self._paint_depth_texture.read(alignment=1)
        rgba = np.flipud(np.frombuffer(raw, dtype=np.uint8).reshape(camera.height, camera.width, 4)).copy()
        face_encoded = np.flipud(
            np.frombuffer(face_id_raw, dtype=np.uint32).reshape(camera.height, camera.width)
        ).copy()
        paint = np.flipud(np.frombuffer(paint_raw, dtype=np.uint8).reshape(camera.height, camera.width, 4)).copy()
        region_index = np.flipud(
            np.frombuffer(paint_id_raw, dtype=np.uint32).reshape(camera.height, camera.width)
        ).copy()
        bridge_depth = np.flipud(np.frombuffer(bridge_depth_raw, dtype=np.float32).reshape(camera.height, camera.width))
        paint_depth = np.flipud(np.frombuffer(paint_depth_raw, dtype=np.float32).reshape(camera.height, camera.width))
        depth_visible = (bridge_depth < 1.0) & (paint_depth <= bridge_depth+2e-6)
        region_index[~depth_visible] = 0
        paint_alpha = (paint[..., 3:4].astype(np.float32)/255.0)*depth_visible[..., None]
        rgba[..., :3] = np.clip(
            rgba[..., :3].astype(np.float32)*(1.0-paint_alpha)
            + paint[..., :3].astype(np.float32)*paint_alpha,
            0, 255,
        ).astype(np.uint8)
        rgba[..., 3] = np.maximum(rgba[..., 3], paint[..., 3])
        if apply_target_distortion and any(abs(value) > 1e-15 for value in (
            camera.k1, camera.k2, camera.k3, camera.k4, camera.t1, camera.t2,
        )):
            rgba = warp_ideal_render_to_distorted(rgba, camera)
            region_index = warp_ideal_ids_to_distorted(region_index, camera)
            face_encoded = warp_ideal_ids_to_distorted(face_encoded, camera)
        face_id = face_encoded.astype(np.int64)-1
        face_id[face_encoded == 0] = -1
        return RenderedFrame(
            rgba=rgba, camera=camera, depth_buffer=bridge_depth,
            region_index=region_index, face_id=face_id, near=near, far=far,
        )

    def region_id_at(self, frame: RenderedFrame, x: int, y: int) -> str | None:
        if x < 0 or y < 0 or y >= frame.region_index.shape[0] or x >= frame.region_index.shape[1]:
            return None
        index = int(frame.region_index[y, x])
        return self.region_ids[index-1] if 1 <= index <= len(self.region_ids) else None

    def face_id_at(self, frame: RenderedFrame, x: int, y: int) -> int | None:
        if x < 0 or y < 0 or y >= frame.face_id.shape[0] or x >= frame.face_id.shape[1]:
            return None
        value = int(frame.face_id[y, x])
        return value if value >= 0 else None

    def camera_id_at(
        self,
        frame: RenderedFrame,
        x: float,
        y: float,
        *,
        point_size: float,
    ) -> str | None:
        camera = frame.camera
        camera_points = (
            camera.world_to_camera_rotation
            @ (self.camera_centers_local - (camera.center_world-self.mesh.origin_world)).T
        ).T
        valid = camera_points[:, 2] > frame.near
        if not np.any(valid):
            return None
        indices = np.flatnonzero(valid)
        points = camera_points[valid]
        normalized_x = points[:, 0]/points[:, 2]
        normalized_y = points[:, 1]/points[:, 2]
        projected_x = camera.fx*normalized_x + camera.skew*normalized_y + camera.cx
        projected_y = camera.fy*normalized_y + camera.cy
        distance2 = (projected_x-x)**2 + (projected_y-y)**2
        pixel_x = np.clip(np.rint(projected_x).astype(np.int64), 0, frame.depth_buffer.shape[1]-1)
        pixel_y = np.clip(np.rint(projected_y).astype(np.int64), 0, frame.depth_buffer.shape[0]-1)
        ndc_z = (frame.far+frame.near)/(frame.far-frame.near) - (
            2.0*frame.far*frame.near
        )/(points[:, 2]*(frame.far-frame.near))
        point_depth = 0.5*(ndc_z+1.0)
        bridge_depth = frame.depth_buffer[pixel_y, pixel_x]
        visible = (bridge_depth >= 1.0) | (point_depth <= bridge_depth+2e-6)
        distance2[~visible] = np.inf
        nearest = int(np.argmin(distance2))
        radius = max(3.0, float(point_size)*0.65+2.0)
        return self.camera_ids[int(indices[nearest])] if np.isfinite(distance2[nearest]) and float(distance2[nearest]) <= radius*radius else None

    def selected_camera_frustum(self, camera: ViewerCamera, depth: float = 2.0) -> np.ndarray:
        pixels = np.asarray([
            [0.0, 0.0], [camera.width-1.0, 0.0],
            [camera.width-1.0, camera.height-1.0], [0.0, camera.height-1.0],
        ])
        corners = camera.center_world + camera_rays_for_pixels(pixels, camera)*depth
        return np.vstack((camera.center_world, corners)) - self.mesh.origin_world

    def release(self) -> None:
        for index_buffer, vao in self._paint_resources.values():
            vao.release(); index_buffer.release()
        for resource in (
            self._paint_framebuffer, self._paint_id_texture, self._paint_depth_texture,
            self._paint_texture, self._framebuffer, self._face_id_texture,
            self._depth_texture, self._color_texture,
            self.camera_center_vao, self.camera_center_buffer,
            self.frustum_vao, self.frustum_buffer,
            self.bridge_vao, self.face_buffer, self.position_buffer,
            self.point_program, self.paint_program, self.bridge_program,
        ):
            if resource is not None:
                resource.release()
        self.ctx.release()
