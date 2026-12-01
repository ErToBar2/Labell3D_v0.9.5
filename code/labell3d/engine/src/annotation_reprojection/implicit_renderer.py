from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera import maximum_valid_normalized_radius
from .gpu_renderer import RendererUnavailable, _VERTEX_SHADER
from .mesh_cache import MeshCache
from .meshlets import (
    CameraMeshletProjection,
    MeshletCache,
    MeshletWorldContext,
    conservative_meshlet_selection,
    prepare_camera_meshlet_projection,
    selected_face_arrays,
)
from .models import Camera
from .profiling import StageProfiler
from .roi import camera_for_roi

# Module parameters. Explicit configuration overrides take precedence.
IMPLICIT_RENDERER_DEFAULT_TARGET_POOL_SIZE = 3
IMPLICIT_RENDERER_DEFAULT_NEAR = 0.05
IMPLICIT_RENDERER_DEFAULT_FAR = 500.0
IMPLICIT_RENDERER_DEFAULT_DISTORTION_SAFETY = 4.0
IMPLICIT_RENDERER_DEFAULT_CROP_READBACK = False
IMPLICIT_RENDERER_DEFAULT_RESERVE = 12
IMPLICIT_RENDERER_DEFAULT_RESERVE_2 = 4
IMPLICIT_RENDERER_DEFAULT_RESERVE_3 = 20
IMPLICIT_RENDERER_INIT_SELF_ASSOCIATION_BUFFER_SETTING = 16
IMPLICIT_RENDERER_INIT_SELF_CAMERA_BUFFER_SETTING = 4
IMPLICIT_RENDERER_INIT_SELF_POLYGON_BUFFER_SETTING = 8
IMPLICIT_RENDERER_DEFAULT_RESERVE_4 = 40
IMPLICIT_RENDERER_DEFAULT_RESERVE_5 = 10
IMPLICIT_RENDERER_DEFAULT_RESERVE_6 = 2
IMPLICIT_RENDERER_DEFAULT_RESERVE_7 = 3



_IMPLICIT_GEOMETRY_SHADER = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
layout(std430, binding=0) readonly buffer SelectedFaceIds { uint selected_face_ids[]; };
in vec3 v_position[];
in vec3 v_camera_position[];
in float v_depth[];
out vec3 g_barycentric;
out vec3 g_position;
out vec3 g_camera_position;
out float g_depth;
flat out uint g_face_id;
void main() {
    uint face_id = selected_face_ids[gl_PrimitiveIDIn];
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        g_barycentric = vec3(i==0, i==1, i==2);
        g_position = v_position[i];
        g_camera_position = v_camera_position[i];
        g_depth = v_depth[i];
        g_face_id = face_id;
        EmitVertex();
    }
    EndPrimitive();
}
"""


_IMPLICIT_MEMBERSHIP = r"""
layout(std430, binding=1) readonly buffer FaceOffsets { uint face_offsets[]; };
layout(std430, binding=2) readonly buffer Associations { uint associations[]; };
layout(std430, binding=3) readonly buffer SourceCameras { float source_camera_data[]; };
layout(std430, binding=4) readonly buffer PolygonVertices { float polygon_xy[]; };

bool source_polygon_contains(uint association_index, vec3 position_local) {
    uint association_base = association_index * 4u;
    uint camera_index = associations[association_base + 1u];
    uint polygon_offset = associations[association_base + 2u];
    uint polygon_count = associations[association_base + 3u];
    uint camera_base = camera_index * 28u;
    vec3 center = vec3(
        source_camera_data[camera_base],
        source_camera_data[camera_base+1u],
        source_camera_data[camera_base+2u]
    );
    vec3 delta = position_local - center;
    vec3 c = vec3(
        source_camera_data[camera_base+4u]*delta.x + source_camera_data[camera_base+5u]*delta.y + source_camera_data[camera_base+6u]*delta.z,
        source_camera_data[camera_base+7u]*delta.x + source_camera_data[camera_base+8u]*delta.y + source_camera_data[camera_base+9u]*delta.z,
        source_camera_data[camera_base+10u]*delta.x + source_camera_data[camera_base+11u]*delta.y + source_camera_data[camera_base+12u]*delta.z
    );
    if (c.z <= 1e-8) return false;
    float x = c.x/c.z;
    float y = c.y/c.z;
    float r2 = x*x+y*y;
    float maximum_radius=source_camera_data[camera_base+25u];
    if(r2>maximum_radius*maximum_radius) return false;
    float k1=source_camera_data[camera_base+19u];
    float k2=source_camera_data[camera_base+20u];
    float k3=source_camera_data[camera_base+21u];
    float k4=source_camera_data[camera_base+22u];
    float t1=source_camera_data[camera_base+23u];
    float t2=source_camera_data[camera_base+24u];
    float radial=1.0+k1*r2+k2*r2*r2+k3*r2*r2*r2+k4*r2*r2*r2*r2;
    float xd=x*radial+2.0*t1*x*y+t2*(r2+2.0*x*x);
    float yd=y*radial+t1*(r2+2.0*y*y)+2.0*t2*x*y;
    float u=source_camera_data[camera_base+14u]*xd+source_camera_data[camera_base+18u]*yd+source_camera_data[camera_base+16u];
    float v=source_camera_data[camera_base+15u]*yd+source_camera_data[camera_base+17u];
    bool inside=false;
    uint previous=polygon_count-1u;
    for(uint current=0u; current<polygon_count; ++current){
        uint first=(polygon_offset+current)*2u;
        uint second=(polygon_offset+previous)*2u;
        float xi=polygon_xy[first]; float yi=polygon_xy[first+1u];
        float xj=polygon_xy[second]; float yj=polygon_xy[second+1u];
        bool crosses=((yi>v)!=(yj>v)) && (u < (xj-xi)*(v-yi)/(yj-yi)+xi);
        if(crosses) inside=!inside;
        previous=current;
    }
    return inside;
}

uint implicit_region(uint face_id, vec3 position_local){
    uint selected=0u;
    uint start=face_offsets[face_id];
    uint end=face_offsets[face_id+1u];
    for(uint association=start; association<end; ++association){
        if(source_polygon_contains(association, position_local)){
            uint region=associations[association*4u];
            if(selected==0u || region<selected) selected=region;
        }
    }
    return selected;
}
"""


_VISIBLE_FRAGMENT_SHADER = (
    r"""
#version 430
in vec3 g_barycentric;
in vec3 g_position;
in vec3 g_camera_position;
in float g_depth;
flat in uint g_face_id;
layout(location=0) out uint out_region;
layout(location=1) out uint out_primitive;
layout(location=2) out vec3 out_barycentric;
uniform float near_plane;
uniform float maximum_normalized_radius;
"""
    + _IMPLICIT_MEMBERSHIP
    + r"""
void main(){
    if(g_camera_position.z<=near_plane) discard;
    vec2 normalized=g_camera_position.xy/g_camera_position.z;
    if(dot(normalized,normalized)>maximum_normalized_radius*maximum_normalized_radius) discard;
    out_region=implicit_region(g_face_id,g_position);
    out_primitive=g_face_id+1u;
    out_barycentric=g_barycentric;
}
"""
)


_PROJECTED_FRAGMENT_SHADER = (
    r"""
#version 430
in vec3 g_barycentric;
in vec3 g_position;
in vec3 g_camera_position;
in float g_depth;
flat in uint g_face_id;
layout(location=0) out uint out_region;
uniform float near_plane;
uniform float maximum_normalized_radius;
"""
    + _IMPLICIT_MEMBERSHIP
    + r"""
void main(){
    if(g_camera_position.z<=near_plane) discard;
    vec2 normalized=g_camera_position.xy/g_camera_position.z;
    if(dot(normalized,normalized)>maximum_normalized_radius*maximum_normalized_radius) discard;
    uint region=implicit_region(g_face_id,g_position);
    if(region==0u) discard;
    out_region=region;
}
"""
)


_REGION_REDUCTION_SHADER = r"""
#version 430
layout(local_size_x=16, local_size_y=16) in;
layout(r32ui, binding=0) readonly uniform uimage2D visible_regions;
layout(r32ui, binding=1) readonly uniform uimage2D projected_regions;
layout(std430, binding=5) buffer RegionStatistics { uint statistics[]; };
uniform uint region_count;
void main(){
    ivec2 pixel=ivec2(gl_GlobalInvocationID.xy);
    ivec2 size=imageSize(visible_regions);
    if(pixel.x>=size.x || pixel.y>=size.y) return;
    uint visible=imageLoad(visible_regions,pixel).r;
    if(visible>0u && visible<region_count){
        uint base=visible*10u;
        atomicAdd(statistics[base],1u);
        atomicMin(statistics[base+2u],uint(pixel.x));
        atomicMin(statistics[base+3u],uint(pixel.y));
        atomicMax(statistics[base+4u],uint(pixel.x));
        atomicMax(statistics[base+5u],uint(pixel.y));
    }
    uint projected=imageLoad(projected_regions,pixel).r;
    if(projected>0u && projected<region_count){
        uint base=projected*10u;
        atomicAdd(statistics[base+1u],1u);
        atomicMin(statistics[base+6u],uint(pixel.x));
        atomicMin(statistics[base+7u],uint(pixel.y));
        atomicMax(statistics[base+8u],uint(pixel.x));
        atomicMax(statistics[base+9u],uint(pixel.y));
    }
}
"""


@dataclass(frozen=True)
class ImplicitPaintBatch:
    region_ids: dict[str, int]
    source_camera_ids: tuple[str, ...]
    face_offsets: np.ndarray
    associations: np.ndarray
    source_camera_data: np.ndarray
    polygon_vertices: np.ndarray

    @classmethod
    def from_evidence(
        cls,
        records: list[dict[str, Any]],
        cameras: dict[str, Camera],
        mesh: MeshCache,
        *,
        aliases: dict[str, str] | None = None,
    ) -> "ImplicitPaintBatch":
        accepted = [
            record
            for record in records
            if record.get("accepted_face_ids") and record.get("status") == "accepted"
        ]
        raw_ids = [record["label"]["region_id"] for record in accepted]
        alias_map = aliases or {region_id: region_id for region_id in raw_ids}
        names = sorted({alias_map[region_id] for region_id in raw_ids})
        region_ids = {name: index + 1 for index, name in enumerate(names)}
        camera_ids = tuple(sorted({record["source_camera_id"] for record in accepted}))
        camera_indices = {camera_id: index for index, camera_id in enumerate(camera_ids)}
        camera_values = np.zeros((len(camera_ids), 28), dtype=np.float32)
        for camera_id, index in camera_indices.items():
            camera = cameras[camera_id]
            values = camera_values[index]
            values[0:3] = camera.center_world - mesh.origin_world
            values[3] = camera.width
            values[4:13] = np.asarray(camera.world_to_camera_rotation, dtype=np.float32).reshape(-1)
            values[13] = camera.height
            values[14:25] = (
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                camera.skew,
                camera.k1,
                camera.k2,
                camera.k3,
                camera.k4,
                camera.t1,
                camera.t2,
            )
            values[25] = maximum_valid_normalized_radius(camera)
        polygon_values: list[tuple[float, float]] = []
        by_face: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for record in sorted(accepted, key=lambda item: item["label"]["region_id"]):
            vertices = [tuple(float(value) for value in vertex) for vertex in record["label"]["pixel_vertices"]]
            offset = len(polygon_values)
            polygon_values.extend(vertices)
            raw_region = record["label"]["region_id"]
            association = (
                region_ids[alias_map[raw_region]],
                camera_indices[record["source_camera_id"]],
                offset,
                len(vertices),
            )
            for face_id in record["accepted_face_ids"]:
                by_face[int(face_id)].append(association)
        offsets = np.zeros(len(mesh.faces) + 1, dtype=np.uint32)
        ordered_by_face = {
            face_id: sorted(set(values)) for face_id, values in sorted(by_face.items())
        }
        for face_id, values in ordered_by_face.items():
            offsets[face_id + 1] = len(values)
        np.cumsum(offsets, out=offsets)
        association_values = np.empty((int(offsets[-1]), 4), dtype=np.uint32)
        for face_id, values in ordered_by_face.items():
            start = int(offsets[face_id])
            association_values[start : start + len(values)] = values
        return cls(
            region_ids=region_ids,
            source_camera_ids=camera_ids,
            face_offsets=offsets,
            associations=association_values,
            source_camera_data=camera_values.reshape(-1),
            polygon_vertices=np.asarray(polygon_values, dtype=np.float32).reshape(-1, 2),
        )


@dataclass(frozen=True)
class ImplicitPaintRender:
    region_id: np.ndarray
    projected_region_id: np.ndarray
    primitive_id: np.ndarray
    barycentric: np.ndarray
    numeric_region_ids: dict[str, int]
    roi_xyxy: tuple[int, int, int, int]
    diagnostics: dict[str, int]
    region_statistics: dict[str, dict[str, int]]


@dataclass
class _ReadbackSlot:
    visible_region: Any
    projected_region: Any
    primitive: Any
    barycentric: Any

    def release(self) -> None:
        self.visible_region.release(); self.projected_region.release()
        self.primitive.release(); self.barycentric.release()


@dataclass
class _Targets:
    visible_fbo: Any
    projected_fbo: Any
    visible_depth: Any
    projected_depth: Any
    visible_region: Any
    projected_region: Any
    primitive: Any
    barycentric: Any
    readback_slots: tuple[_ReadbackSlot, _ReadbackSlot]
    next_readback_slot: int = 0

    def release(self) -> None:
        self.visible_fbo.release(); self.projected_fbo.release()
        self.visible_depth.release(); self.projected_depth.release()
        self.visible_region.release(); self.projected_region.release()
        self.primitive.release(); self.barycentric.release()
        for slot in self.readback_slots: slot.release()


class ModernGLImplicitPaintRenderer:
    def __init__(
        self,
        mesh: MeshCache,
        meshlets: MeshletCache,
        paint: ImplicitPaintBatch,
        *,
        target_pool_size: int = IMPLICIT_RENDERER_DEFAULT_TARGET_POOL_SIZE,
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
        self.mesh = mesh
        self.meshlets = meshlets
        self.meshlet_world_context = MeshletWorldContext.from_cache(
            meshlets, mesh.origin_world
        )
        self.paint = paint
        self.target_pool_size = max(1, int(target_pool_size))
        self.visible_program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_IMPLICIT_GEOMETRY_SHADER,
            fragment_shader=_VISIBLE_FRAGMENT_SHADER,
        )
        self.projected_program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            geometry_shader=_IMPLICIT_GEOMETRY_SHADER,
            fragment_shader=_PROJECTED_FRAGMENT_SHADER,
        )
        self.reduction_program = self.ctx.compute_shader(_REGION_REDUCTION_SHADER)
        self.position_buffer = self.ctx.buffer(np.ascontiguousarray(mesh.positions, dtype=np.float32).tobytes())
        self.index_buffer = self.ctx.buffer(reserve=IMPLICIT_RENDERER_DEFAULT_RESERVE)
        self.selected_face_buffer = self.ctx.buffer(reserve=IMPLICIT_RENDERER_DEFAULT_RESERVE_2)
        self.indirect_buffer = self.ctx.buffer(reserve=IMPLICIT_RENDERER_DEFAULT_RESERVE_3)
        self.face_offsets_buffer = self.ctx.buffer(np.ascontiguousarray(paint.face_offsets).tobytes())
        self.association_buffer = self.ctx.buffer(
            np.ascontiguousarray(paint.associations).tobytes() or bytes(IMPLICIT_RENDERER_INIT_SELF_ASSOCIATION_BUFFER_SETTING)
        )
        self.camera_buffer = self.ctx.buffer(
            np.ascontiguousarray(paint.source_camera_data).tobytes() or bytes(IMPLICIT_RENDERER_INIT_SELF_CAMERA_BUFFER_SETTING)
        )
        self.polygon_buffer = self.ctx.buffer(
            np.ascontiguousarray(paint.polygon_vertices).tobytes() or bytes(IMPLICIT_RENDERER_INIT_SELF_POLYGON_BUFFER_SETTING)
        )
        self.statistics_buffer = self.ctx.buffer(
            reserve=max(IMPLICIT_RENDERER_DEFAULT_RESERVE_4, (len(paint.region_ids) + 1) * IMPLICIT_RENDERER_DEFAULT_RESERVE_5 * IMPLICIT_RENDERER_DEFAULT_RESERVE_2)
        )
        self.visible_vao = self.ctx.vertex_array(
            self.visible_program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=self.index_buffer,
            index_element_size=4,
        )
        self.projected_vao = self.ctx.vertex_array(
            self.projected_program,
            [(self.position_buffer, "3f", "in_position")],
            index_buffer=self.index_buffer,
            index_element_size=4,
        )
        self.targets: OrderedDict[tuple[int, int], _Targets] = OrderedDict()

    def _bind_storage(self) -> None:
        self.selected_face_buffer.bind_to_storage_buffer(0)
        self.face_offsets_buffer.bind_to_storage_buffer(1)
        self.association_buffer.bind_to_storage_buffer(2)
        self.camera_buffer.bind_to_storage_buffer(3)
        self.polygon_buffer.bind_to_storage_buffer(4)

    def prepare_camera_projection(
        self,
        camera: Camera,
        *,
        near: float = IMPLICIT_RENDERER_DEFAULT_NEAR,
        far: float = IMPLICIT_RENDERER_DEFAULT_FAR,
        distortion_safety: float = IMPLICIT_RENDERER_DEFAULT_DISTORTION_SAFETY,
    ) -> CameraMeshletProjection:
        """Prepare exact conservative culling values once for this camera."""
        return prepare_camera_meshlet_projection(
            self.meshlets,
            self.mesh.origin_world,
            camera,
            near_m=near,
            far_m=far,
            distortion_safety=distortion_safety,
            world_context=self.meshlet_world_context,
        )

    def _set_uniforms(self, program: Any, camera: Camera, near: float, far: float) -> None:
        values = {
            "camera_center_local": tuple((camera.center_world - self.mesh.origin_world).astype(float)),
            "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
            "skew": camera.skew, "k1": camera.k1, "k2": camera.k2,
            "k3": camera.k3, "k4": camera.k4, "t1": camera.t1, "t2": camera.t2,
            "image_width": float(camera.width), "image_height": float(camera.height),
            "near_plane": near, "far_plane": far,
            "maximum_normalized_radius": maximum_valid_normalized_radius(camera),
        }
        for name, value in values.items():
            program[name].value = value
        program["world_to_camera_rotation"].write(
            np.asarray(camera.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )

    def _targets(self, width: int, height: int) -> _Targets:
        key = (width, height)
        result = self.targets.pop(key, None)
        if result is not None:
            self.targets[key] = result
            return result
        visible_region = self.ctx.texture(key, 1, dtype="u4")
        primitive = self.ctx.texture(key, 1, dtype="u4")
        barycentric = self.ctx.texture(key, 3, dtype="f2")
        projected_region = self.ctx.texture(key, 1, dtype="u4")
        visible_depth = self.ctx.depth_texture(key)
        projected_depth = self.ctx.depth_texture(key)
        visible_fbo = self.ctx.framebuffer(
            color_attachments=[visible_region, primitive, barycentric], depth_attachment=visible_depth
        )
        projected_fbo = self.ctx.framebuffer(
            color_attachments=[projected_region], depth_attachment=projected_depth
        )
        pixels = width * height
        readback_slots = tuple(
            _ReadbackSlot(
                visible_region=self.ctx.buffer(reserve=pixels * IMPLICIT_RENDERER_DEFAULT_RESERVE_2),
                projected_region=self.ctx.buffer(reserve=pixels * IMPLICIT_RENDERER_DEFAULT_RESERVE_2),
                primitive=self.ctx.buffer(reserve=pixels * IMPLICIT_RENDERER_DEFAULT_RESERVE_2),
                barycentric=self.ctx.buffer(reserve=pixels * IMPLICIT_RENDERER_DEFAULT_RESERVE_7 * IMPLICIT_RENDERER_DEFAULT_RESERVE_6),
            )
            for _ in range(2)
        )
        result = _Targets(
            visible_fbo, projected_fbo, visible_depth, projected_depth,
            visible_region, projected_region, primitive, barycentric,
            readback_slots,  # type: ignore[arg-type]
        )
        self.targets[key] = result
        while len(self.targets) > self.target_pool_size:
            _, removed = self.targets.popitem(last=False)
            removed.release()
        return result

    def render_tile(
        self,
        camera: Camera,
        roi_xyxy: tuple[int, int, int, int],
        *,
        near: float = IMPLICIT_RENDERER_DEFAULT_NEAR,
        far: float = IMPLICIT_RENDERER_DEFAULT_FAR,
        distortion_safety: float = IMPLICIT_RENDERER_DEFAULT_DISTORTION_SAFETY,
        profiler: StageProfiler | None = None,
        camera_projection: CameraMeshletProjection | None = None,
        crop_readback: bool = IMPLICIT_RENDERER_DEFAULT_CROP_READBACK,
    ) -> ImplicitPaintRender:
        profile = profiler or StageProfiler()
        with profile.measure("target_meshlet_culling"):
            selected = conservative_meshlet_selection(
                self.meshlets, self.mesh.origin_world, camera,
                roi_xyxy=roi_xyxy, near_m=near, far_m=far,
                distortion_safety=distortion_safety,
                world_context=self.meshlet_world_context,
                camera_projection=camera_projection,
            )
            faces, face_ids = selected_face_arrays(self.meshlets, selected)
        tiled = camera_for_roi(camera, roi_xyxy)
        target = self._targets(tiled.width, tiled.height)
        with profile.measure("target_meshlet_upload"):
            index_bytes = faces.tobytes(); face_bytes = face_ids.tobytes()
            self.index_buffer.orphan(max(12, len(index_bytes)))
            self.selected_face_buffer.orphan(max(4, len(face_bytes)))
            if index_bytes:
                self.index_buffer.write(index_bytes)
                self.selected_face_buffer.write(face_bytes)
                self.indirect_buffer.write(
                    np.asarray([faces.size, 1, 0, 0, 0], dtype=np.uint32).tobytes()
                )
            self._bind_storage()
        with profile.measure("gpu_implicit_render"):
            target.visible_fbo.use()
            target.visible_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self.ctx.enable(self.moderngl.DEPTH_TEST)
            self._set_uniforms(self.visible_program, tiled, near, far)
            if len(faces):
                self.visible_vao.render_indirect(
                    self.indirect_buffer, mode=self.moderngl.TRIANGLES, count=1
                )
            target.projected_fbo.use()
            target.projected_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self.ctx.enable(self.moderngl.DEPTH_TEST)
            self._set_uniforms(self.projected_program, tiled, near, far)
            if len(faces):
                self.projected_vao.render_indirect(
                    self.indirect_buffer, mode=self.moderngl.TRIANGLES, count=1
                )

        with profile.measure("gpu_region_reduction"):
            statistics = np.zeros((len(self.paint.region_ids) + 1, 10), dtype=np.uint32)
            statistics[:, 2:4] = np.iinfo(np.uint32).max
            statistics[:, 6:8] = np.iinfo(np.uint32).max
            self.statistics_buffer.orphan(statistics.nbytes)
            self.statistics_buffer.write(statistics.tobytes())
            self.statistics_buffer.bind_to_storage_buffer(5)
            target.visible_region.bind_to_image(0, read=True, write=False)
            target.projected_region.bind_to_image(1, read=True, write=False)
            self.reduction_program["region_count"].value = len(self.paint.region_ids) + 1
            self.reduction_program.run(
                group_x=(tiled.width + 15) // 16,
                group_y=(tiled.height + 15) // 16,
            )
            self.ctx.memory_barrier()
            self.ctx.finish()
            statistics = np.frombuffer(
                self.statistics_buffer.read(), dtype="<u4"
            ).reshape(-1, 10).copy()
        has_pixels = bool(np.any(statistics[1:, 0:2] > 0))

        slot_index = target.next_readback_slot
        target.next_readback_slot = (slot_index + 1) % len(target.readback_slots)
        slot = target.readback_slots[slot_index]

        def read(
            buffer: Any, channels: int, dtype: str, width: int, height: int
        ) -> np.ndarray:
            item_size = np.dtype(dtype).itemsize
            raw = buffer.read(size=width * height * channels * item_size)
            shape = (height, width, channels) if channels > 1 else (height, width)
            return np.flipud(np.frombuffer(raw, dtype=dtype).reshape(shape)).copy()

        with profile.measure("gpu_implicit_readback"):
            if has_pixels:
                active = statistics[1:]
                visible_rows = active[:, 0] > 0
                projected_rows = active[:, 1] > 0
                if crop_readback:
                    gl_x0 = int(
                        min(
                            np.min(active[visible_rows, 2]) if np.any(visible_rows) else tiled.width,
                            np.min(active[projected_rows, 6]) if np.any(projected_rows) else tiled.width,
                        )
                    )
                    gl_y0 = int(
                        min(
                            np.min(active[visible_rows, 3]) if np.any(visible_rows) else tiled.height,
                            np.min(active[projected_rows, 7]) if np.any(projected_rows) else tiled.height,
                        )
                    )
                    gl_x1 = int(
                        max(
                            np.max(active[visible_rows, 4]) if np.any(visible_rows) else -1,
                            np.max(active[projected_rows, 8]) if np.any(projected_rows) else -1,
                        )
                    ) + 1
                    gl_y1 = int(
                        max(
                            np.max(active[visible_rows, 5]) if np.any(visible_rows) else -1,
                            np.max(active[projected_rows, 9]) if np.any(projected_rows) else -1,
                        )
                    ) + 1
                else:
                    gl_x0, gl_y0, gl_x1, gl_y1 = (
                        0, 0, tiled.width, tiled.height
                    )
                crop_width = gl_x1 - gl_x0
                crop_height = gl_y1 - gl_y0
                viewport = (gl_x0, gl_y0, crop_width, crop_height)
                target.visible_fbo.read_into(
                    slot.visible_region, viewport=viewport, components=1,
                    attachment=0, alignment=1, dtype="u4",
                )
                target.projected_fbo.read_into(
                    slot.projected_region, viewport=viewport, components=1,
                    attachment=0, alignment=1, dtype="u4",
                )
                target.visible_fbo.read_into(
                    slot.primitive, viewport=viewport, components=1,
                    attachment=1, alignment=1, dtype="u4",
                )
                target.visible_fbo.read_into(
                    slot.barycentric, viewport=viewport, components=3,
                    attachment=2, alignment=1, dtype="f2",
                )
                visible = read(slot.visible_region, 1, "<u4", crop_width, crop_height)
                projected = read(slot.projected_region, 1, "<u4", crop_width, crop_height)
                primitive = read(slot.primitive, 1, "<u4", crop_width, crop_height)
                barycentric = read(slot.barycentric, 3, "<f2", crop_width, crop_height)
                readback_bytes = int(
                    visible.nbytes + projected.nbytes + primitive.nbytes + barycentric.nbytes
                )
                source_x0, source_y0, _, _ = roi_xyxy
                cropped_roi = (
                    source_x0 + gl_x0,
                    source_y0 + (tiled.height - gl_y1),
                    source_x0 + gl_x1,
                    source_y0 + (tiled.height - gl_y0),
                )
            else:
                empty_shape = (0, 0) if crop_readback else (tiled.height, tiled.width)
                visible = np.zeros(empty_shape, dtype=np.uint32)
                projected = np.zeros_like(visible)
                primitive = np.zeros_like(visible)
                barycentric = np.zeros(empty_shape + (3,), dtype=np.float16)
                readback_bytes = int(statistics.nbytes)
                cropped_roi = (
                    (roi_xyxy[0], roi_xyxy[1], roi_xyxy[0], roi_xyxy[1])
                    if crop_readback
                    else roi_xyxy
                )
        inverse_regions = {numeric: name for name, numeric in self.paint.region_ids.items()}
        region_statistics = {
            inverse_regions[index]: {
                "visible_pixels": int(statistics[index, 0]),
                "projected_pixels": int(statistics[index, 1]),
                "min_x": int(statistics[index, 2]),
                "min_y": int(statistics[index, 3]),
                "max_x": int(statistics[index, 4]),
                "max_y": int(statistics[index, 5]),
                "projected_min_x": int(statistics[index, 6]),
                "projected_min_y": int(statistics[index, 7]),
                "projected_max_x": int(statistics[index, 8]),
                "projected_max_y": int(statistics[index, 9]),
            }
            for index in range(1, len(statistics))
            if statistics[index, 0] > 0 or statistics[index, 1] > 0
        }
        return ImplicitPaintRender(
            region_id=visible,
            projected_region_id=projected,
            primitive_id=primitive,
            barycentric=barycentric,
            numeric_region_ids=dict(self.paint.region_ids),
            roi_xyxy=cropped_roi,
            diagnostics={
                "selected_meshlet_count": int(len(selected)),
                "selected_face_count": int(len(faces)),
                "readback_bytes": readback_bytes,
                "readback_slot": slot_index,
                "render_roi_xyxy": list(roi_xyxy),
                "readback_roi_xyxy": list(cropped_roi),
                "cropped_readback": bool(crop_readback),
            },
            region_statistics=region_statistics,
        )

    def release(self) -> None:
        for target in self.targets.values(): target.release()
        self.targets.clear()
        self.visible_vao.release(); self.projected_vao.release()
        self.statistics_buffer.release(); self.reduction_program.release()
        self.polygon_buffer.release(); self.camera_buffer.release()
        self.association_buffer.release(); self.face_offsets_buffer.release()
        self.indirect_buffer.release(); self.selected_face_buffer.release()
        self.index_buffer.release(); self.position_buffer.release()
        self.visible_program.release(); self.projected_program.release(); self.ctx.release()
