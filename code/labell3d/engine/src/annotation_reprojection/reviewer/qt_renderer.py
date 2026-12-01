from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from annotation_reprojection.camera import maximum_valid_normalized_radius

from .data import MeshData, PaintRegion, ViewerCamera
from .distortion import camera_rays_for_pixels


class NativeRendererError(RuntimeError):
    pass


@dataclass(frozen=True)
class NativePick:
    face_id: int | None
    accepted_region_id: str | None
    diagnostic_region_id: str | None
    point_local: np.ndarray | None


def prediction_surface_visualization(
    mesh: MeshData, region: PaintRegion,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand mapped prediction cells to their supporting HQ mesh faces.

    Surface cells remain the authoritative geometry for metrics and matching.
    The reviewer deliberately paints each touched mesh triangle in full so a
    mapped damage reads as a continuous surface map instead of a cloud of tiny
    sub-face samples.
    """

    face_ids = np.asarray(region.accepted_face_ids, dtype=np.uint32)
    if not len(face_ids) and len(region.surface_cell_face_ids):
        face_ids = np.unique(
            np.asarray(region.surface_cell_face_ids, dtype=np.uint32)
        )
    else:
        face_ids = np.unique(face_ids)
    if not len(face_ids):
        return np.empty((0, 3, 3), dtype=np.float32), face_ids
    if int(face_ids[-1]) >= len(mesh.faces):
        raise NativeRendererError(
            f"prediction visualization references mesh face {int(face_ids[-1])}, "
            f"but the mesh has only {len(mesh.faces)} faces"
        )
    triangles = np.asarray(
        mesh.positions[np.asarray(mesh.faces[face_ids], dtype=np.uint32)],
        dtype=np.float32,
    )
    return triangles, face_ids


_TARGET_VERTEX_SHADER = r"""
#version 430
in vec3 in_position;
uniform mat3 target_rotation;
uniform vec3 target_center_local;
uniform float fx; uniform float fy; uniform float cx; uniform float cy; uniform float skew;
uniform float target_k1; uniform float target_k2; uniform float target_k3; uniform float target_k4;
uniform float target_t1; uniform float target_t2;
uniform float image_width; uniform float image_height;
uniform float near_plane; uniform float far_plane;
uniform float target_maximum_normalized_radius;
uniform float point_size;
out vec3 vs_local_position;
out float vs_target_depth;
out float vs_projection_valid;
void main() {
    vec3 c = target_rotation * (in_position-target_center_local);
    float safe_z = max(c.z, 1e-8);
    float x = c.x/safe_z;
    float y = c.y/safe_z;
    float r2 = x*x+y*y;
    vs_projection_valid = (
        c.z > near_plane && r2 <= target_maximum_normalized_radius*target_maximum_normalized_radius
    ) ? 1.0 : 0.0;
    float radial = 1.0+target_k1*r2+target_k2*r2*r2
                 +target_k3*r2*r2*r2+target_k4*r2*r2*r2*r2;
    float xd = x*radial+2.0*target_t1*x*y+target_t2*(r2+2.0*x*x);
    float yd = y*radial+target_t1*(r2+2.0*y*y)+2.0*target_t2*x*y;
    float u = fx*xd + skew*yd + cx;
    float v = fy*yd + cy;
    float ndc_x = 2.0*u/image_width-1.0;
    float ndc_y = 1.0-2.0*v/image_height;
    float ndc_z = (far_plane+near_plane)/(far_plane-near_plane)
                 -(2.0*far_plane*near_plane)/(safe_z*(far_plane-near_plane));
    gl_Position = vec4(ndc_x*c.z, ndc_y*c.z, ndc_z*c.z, c.z);
    gl_PointSize = point_size;
    vs_local_position = in_position;
    vs_target_depth = c.z;
}
"""


_TARGET_VERTEX_SHADER_FAST = _TARGET_VERTEX_SHADER.replace(
    "#version 430",
    "#version 430\n#extension GL_ARB_shader_draw_parameters : require",
).replace(
    "out float vs_projection_valid;",
    "out float vs_projection_valid;\nflat out uint vs_meshlet_id;",
).replace(
    "vs_target_depth = c.z;",
    "vs_target_depth = c.z;\n    vs_meshlet_id = gl_BaseInstanceARB;",
)


_BRIDGE_GEOMETRY_FAST = r"""
#version 430
#extension GL_ARB_shader_draw_parameters : require
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
layout(std430, binding=0) readonly buffer OriginalFaceIds { uint original_face_ids[]; };
layout(std430, binding=1) readonly buffer MeshletOffsets { uint meshlet_offsets[]; };
in vec3 vs_local_position[];
in float vs_target_depth[];
in float vs_projection_valid[];
flat in uint vs_meshlet_id[];
out vec3 v_local_position;
flat out uint v_face_id;
out vec2 v_uv;
flat out uint v_material_id;
layout(std430, binding=12) readonly buffer TextureCoordinates { vec2 texture_coordinates[]; };
layout(std430, binding=13) readonly buffer FaceTextureCoordinates { uint face_texture_coordinates[]; };
layout(std430, binding=14) readonly buffer FaceMaterialIds { uint face_material_ids[]; };
uniform float near_plane;
void main() {
    if (vs_projection_valid[0] < 0.5 || vs_projection_valid[1] < 0.5
        || vs_projection_valid[2] < 0.5) return;
    uint ordered_index = meshlet_offsets[vs_meshlet_id[0]] + uint(gl_PrimitiveIDIn);
    uint original_id = original_face_ids[ordered_index] + 1u;
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        v_local_position = vs_local_position[i];
        v_face_id = original_id;
        uint uv_id = face_texture_coordinates[(original_id-1u)*3u+uint(i)];
        v_uv = texture_coordinates[uv_id];
        v_material_id = face_material_ids[original_id-1u];
        EmitVertex();
    }
    EndPrimitive();
}
"""


_BRIDGE_GEOMETRY_FALLBACK = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
in vec3 vs_local_position[];
in float vs_target_depth[];
in float vs_projection_valid[];
out vec3 v_local_position;
flat out uint v_face_id;
out vec2 v_uv;
flat out uint v_material_id;
layout(std430, binding=12) readonly buffer TextureCoordinates { vec2 texture_coordinates[]; };
layout(std430, binding=13) readonly buffer FaceTextureCoordinates { uint face_texture_coordinates[]; };
layout(std430, binding=14) readonly buffer FaceMaterialIds { uint face_material_ids[]; };
uniform float near_plane;
void main() {
    if (vs_projection_valid[0] < 0.5 || vs_projection_valid[1] < 0.5
        || vs_projection_valid[2] < 0.5) return;
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        v_local_position = vs_local_position[i];
        v_face_id = uint(gl_PrimitiveIDIn)+1u;
        uint uv_id = face_texture_coordinates[uint(gl_PrimitiveIDIn)*3u+uint(i)];
        v_uv = texture_coordinates[uv_id];
        v_material_id = face_material_ids[uint(gl_PrimitiveIDIn)];
        EmitVertex();
    }
    EndPrimitive();
}
"""


_BRIDGE_VERTEX_SHADER_DIRECT = r"""
#version 430
layout(std430, binding=0) readonly buffer OriginalFaceIds { uint original_face_ids[]; };
layout(std430, binding=12) readonly buffer TextureCoordinates { vec2 texture_coordinates[]; };
layout(std430, binding=13) readonly buffer FaceTextureCoordinates { uint face_texture_coordinates[]; };
layout(std430, binding=14) readonly buffer FaceMaterialIds { uint face_material_ids[]; };
// The shared NumPy position buffer is tightly packed (three floats, 12-byte
// stride).  A std430 vec3 array would have a 16-byte stride, so address it as
// scalar floats and assemble each position explicitly.
layout(std430, binding=17) readonly buffer BridgePositions { float bridge_position_values[]; };
layout(std430, binding=18) readonly buffer OrderedVertexIds { uint ordered_vertex_ids[]; };
uniform mat3 target_rotation;
uniform vec3 target_center_local;
uniform float fx; uniform float fy; uniform float cx; uniform float cy; uniform float skew;
uniform float target_k1; uniform float target_k2; uniform float target_k3; uniform float target_k4;
uniform float target_t1; uniform float target_t2;
uniform float image_width; uniform float image_height;
uniform float near_plane; uniform float far_plane;
uniform float target_maximum_normalized_radius;
out vec3 v_local_position;
flat out uint v_face_id;
out vec2 v_uv;
flat out uint v_material_id;

vec3 bridge_position(uint vertex_id) {
    uint offset = vertex_id*3u;
    return vec3(
        bridge_position_values[offset],
        bridge_position_values[offset+1u],
        bridge_position_values[offset+2u]
    );
}

bool valid_projection(vec3 local_position) {
    vec3 c = target_rotation*(local_position-target_center_local);
    if (c.z <= near_plane) return false;
    vec2 normalized = c.xy/c.z;
    return dot(normalized, normalized) <= (
        target_maximum_normalized_radius*target_maximum_normalized_radius
    );
}

vec4 projected_position(vec3 local_position) {
    vec3 c = target_rotation*(local_position-target_center_local);
    float safe_z = max(c.z, 1e-8);
    float x = c.x/safe_z; float y = c.y/safe_z; float r2 = x*x+y*y;
    float radial = 1.0+target_k1*r2+target_k2*r2*r2
                 +target_k3*r2*r2*r2+target_k4*r2*r2*r2*r2;
    float xd = x*radial+2.0*target_t1*x*y+target_t2*(r2+2.0*x*x);
    float yd = y*radial+target_t1*(r2+2.0*y*y)+2.0*target_t2*x*y;
    float u = fx*xd+skew*yd+cx; float v = fy*yd+cy;
    float ndc_x = 2.0*u/image_width-1.0;
    float ndc_y = 1.0-2.0*v/image_height;
    float ndc_z = (far_plane+near_plane)/(far_plane-near_plane)
                -(2.0*far_plane*near_plane)/(safe_z*(far_plane-near_plane));
    return vec4(ndc_x*c.z, ndc_y*c.z, ndc_z*c.z, c.z);
}

void main() {
    uint ordered_corner = uint(gl_VertexID);
    uint ordered_face = ordered_corner/3u;
    uint corner = ordered_corner%3u;
    uint first_corner = ordered_face*3u;
    bool triangle_valid = true;
    for (uint i=0u; i<3u; ++i) {
        triangle_valid = triangle_valid && valid_projection(
            bridge_position(ordered_vertex_ids[first_corner+i])
        );
    }
    uint original_id = original_face_ids[ordered_face];
    v_local_position = bridge_position(ordered_vertex_ids[ordered_corner]);
    gl_Position = triangle_valid
        ? projected_position(v_local_position)
        : vec4(2.0, 2.0, 2.0, 1.0);
    v_face_id = original_id+1u;
    uint uv_id = face_texture_coordinates[original_id*3u+corner];
    v_uv = texture_coordinates[uv_id];
    v_material_id = face_material_ids[original_id];
}
"""


_BRIDGE_FRAGMENT_SHADER = r"""
#version 430
in vec3 v_local_position;
flat in uint v_face_id;
in vec2 v_uv;
flat in uint v_material_id;
layout(location=0) out vec4 out_color;
layout(location=1) out uint out_face_id;
layout(location=2) out uint out_accepted_id;
layout(location=3) out uint out_diagnostic_id;
uniform bool use_textures;
uniform bool shade_faces;
uniform sampler2DArray diffuse_textures;
void main() {
    vec3 normal = normalize(cross(dFdx(v_local_position), dFdy(v_local_position)));
    if (!gl_FrontFacing) normal = -normal;
    float shade = 0.48 + 0.42*abs(dot(normal, normalize(vec3(0.35,-0.45,0.82))));
    vec3 base = vec3(0.72,0.75,0.78);
    if (use_textures) base = texture(diffuse_textures, vec3(v_uv.x, 1.0-v_uv.y, float(v_material_id))).rgb;
    out_color = vec4(base*(shade_faces ? shade : 1.0), 1.0);
    out_face_id = v_face_id;
    out_accepted_id = 0u;
    out_diagnostic_id = 0u;
}
"""


_POINT_FRAGMENT_SHADER = r"""
#version 430
layout(location=0) out vec4 out_color;
uniform vec4 point_color;
in float vs_projection_valid;
void main() {
    if (vs_projection_valid < 0.5) discard;
    vec2 centered = gl_PointCoord*2.0-1.0;
    if (dot(centered, centered) > 1.0) discard;
    out_color = point_color;
}
"""


_PRESENT_VERTEX_SHADER = r"""
#version 430
out vec2 v_uv;
void main() {
    const vec2 positions[3] = vec2[3](
        vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0)
    );
    vec2 position = positions[gl_VertexID];
    v_uv = position*0.5+0.5;
    gl_Position = vec4(position, 0.0, 1.0);
}
"""


_PRESENT_FRAGMENT_SHADER = r"""
#version 430
in vec2 v_uv;
layout(location=0) out vec4 out_color;
uniform sampler2D frame_texture;
void main() {
    out_color = texture(frame_texture, v_uv);
}
"""


_DIRECT_PAINT_VERTEX_SHADER = r"""
#version 430
in vec3 in_position;
in uint in_region_slot;
in uint in_face_id;
uniform mat3 target_rotation;
uniform vec3 target_center_local;
uniform float fx; uniform float fy; uniform float cx; uniform float cy; uniform float skew;
uniform float target_k1; uniform float target_k2; uniform float target_k3; uniform float target_k4;
uniform float target_t1; uniform float target_t2;
uniform float image_width; uniform float image_height;
uniform float near_plane; uniform float far_plane;
uniform float target_maximum_normalized_radius;
flat out uint v_region_slot;
flat out uint v_face_id;
out float v_valid;
void main() {
    vec3 c=target_rotation*(in_position-target_center_local);
    float safe_z=max(c.z,1e-8); float x=c.x/safe_z; float y=c.y/safe_z;
    float r2=x*x+y*y;
    v_valid=(c.z>near_plane && r2<=target_maximum_normalized_radius*target_maximum_normalized_radius)?1.0:0.0;
    float radial=1.0+target_k1*r2+target_k2*r2*r2+target_k3*r2*r2*r2+target_k4*r2*r2*r2*r2;
    float xd=x*radial+2.0*target_t1*x*y+target_t2*(r2+2.0*x*x);
    float yd=y*radial+target_t1*(r2+2.0*y*y)+2.0*target_t2*x*y;
    float u=fx*xd+skew*yd+cx; float v=fy*yd+cy;
    float ndc_x=2.0*u/image_width-1.0; float ndc_y=1.0-2.0*v/image_height;
    float ndc_z=(far_plane+near_plane)/(far_plane-near_plane)
        -(2.0*far_plane*near_plane)/(safe_z*(far_plane-near_plane));
    gl_Position=vec4(ndc_x*c.z,ndc_y*c.z,ndc_z*c.z,c.z);
    v_region_slot=in_region_slot; v_face_id=in_face_id+1u;
}
"""


_DIRECT_PAINT_FRAGMENT_SHADER = r"""
#version 430
flat in uint v_region_slot;
flat in uint v_face_id;
in float v_valid;
layout(location=0) out vec4 out_color;
layout(location=1) out uint out_face_id;
layout(location=2) out uint out_accepted_id;
layout(location=3) out uint out_diagnostic_id;
layout(std430,binding=15) readonly buffer RegionColors { vec4 region_colors[]; };
layout(std430,binding=16) readonly buffer VisibleRegions { uint visible_regions[]; };
uniform uint selected_region_slot;
uniform float accepted_opacity;
uniform float highlight_opacity;
uniform int accepted_verified;
void main() {
    if(v_valid<0.5 || visible_regions[v_region_slot]==0u) discard;
    float opacity = v_region_slot==selected_region_slot
        ? highlight_opacity : accepted_opacity;
    if(opacity<=0.001) discard;
    if(v_region_slot==selected_region_slot) out_color=vec4(1.0,0.82,0.05,opacity);
    else {
        vec3 color=region_colors[v_region_slot].rgb;
        if(accepted_verified==0) color=mix(color,vec3(1.0,0.42,0.04),0.25);
        out_color=vec4(color,opacity);
    }
    out_face_id=v_face_id;
    out_accepted_id=v_region_slot+1u;
    out_diagnostic_id=0u;
}
"""


_PAINT_GEOMETRY_SHADER = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
layout(std430, binding=3) readonly buffer PaintFaceIds { uint paint_face_ids[]; };
in vec3 vs_local_position[];
in float vs_target_depth[];
in float vs_projection_valid[];
out vec3 v_local_position;
flat out uint v_paint_face_id;
uniform float near_plane;
void main() {
    if (vs_projection_valid[0] < 0.5 || vs_projection_valid[1] < 0.5
        || vs_projection_valid[2] < 0.5) return;
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        v_local_position = vs_local_position[i];
        v_paint_face_id = paint_face_ids[gl_PrimitiveIDIn]+1u;
        EmitVertex();
    }
    EndPrimitive();
}
"""


_PAINT_FRAGMENT_TEMPLATE = r"""
#version 430
#define MAX_POLYGON_VERTICES 64
in vec3 v_local_position;
flat in uint v_paint_face_id;
layout(location=0) out vec4 out_color;
layout(location=1) out uint out_face_id;
layout(location=2) out uint out_accepted_id;
layout(location=3) out uint out_diagnostic_id;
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
uniform uint paint_accepted_index;
uniform uint paint_diagnostic_index;
bool inside_polygon(vec2 point) {
    bool inside = false;
    int previous = polygon_count-1;
    for (int current=0; current<MAX_POLYGON_VERTICES; ++current) {
        if (current >= polygon_count) break;
        vec2 a = source_polygon[current];
        vec2 b = source_polygon[previous];
        bool crosses = ((a.y > point.y) != (b.y > point.y));
        float denominator = b.y-a.y;
        float x_cross = (b.x-a.x)*(point.y-a.y)
            /(abs(denominator) < 1e-12 ? 1e-12 : denominator)+a.x;
        if (crosses && point.x < x_cross) inside = !inside;
        previous = current;
    }
    return inside;
}
void main() {
    vec3 c = source_rotation*(v_local_position-source_center_local);
    if (c.z <= 1e-8) discard;
    float x = c.x/c.z;
    float y = c.y/c.z;
    float r2 = x*x+y*y;
    float radial = 1.0+source_k1*r2+source_k2*r2*r2
                 +source_k3*r2*r2*r2+source_k4*r2*r2*r2*r2;
    float xd = x*radial+2.0*source_t1*x*y+source_t2*(r2+2.0*x*x);
    float yd = y*radial+source_t1*(r2+2.0*y*y)+2.0*source_t2*x*y;
    float u = source_fx*xd+source_skew*yd+source_cx;
    float v = source_fy*yd+source_cy;
    if (!inside_polygon(vec2(u/source_width,v/source_height))) discard;
    out_color = paint_color;
    out_face_id = v_paint_face_id;
    out_accepted_id = paint_accepted_index;
    out_diagnostic_id = paint_diagnostic_index;
}
"""


_BATCH_PAINT_GEOMETRY_SHADER = r"""
#version 430
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
layout(std430, binding=3) readonly buffer PaintFaceIds { uint paint_face_ids[]; };
layout(std430, binding=11) readonly buffer PaintFaceOffsets { uint paint_face_offsets[]; };
in vec3 vs_local_position[];
in float vs_target_depth[];
in float vs_projection_valid[];
flat in uint vs_meshlet_id[];
out vec3 v_local_position;
flat out uint v_paint_face_id;
flat out uint v_region_slot;
uniform float near_plane;
void main() {
    if (vs_projection_valid[0] < 0.5 || vs_projection_valid[1] < 0.5
        || vs_projection_valid[2] < 0.5) return;
    uint slot = vs_meshlet_id[0];
    uint original_id = paint_face_ids[paint_face_offsets[slot]+uint(gl_PrimitiveIDIn)]+1u;
    for (int i=0; i<3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        v_local_position = vs_local_position[i];
        v_paint_face_id = original_id;
        v_region_slot = slot;
        EmitVertex();
    }
    EndPrimitive();
}
"""


_BATCH_PAINT_FRAGMENT_SHADER = r"""
#version 430
#define MAX_POLYGON_VERTICES 64
in vec3 v_local_position;
flat in uint v_paint_face_id;
flat in uint v_region_slot;
layout(location=0) out vec4 out_color;
layout(location=1) out uint out_face_id;
layout(location=2) out uint out_accepted_id;
layout(location=3) out uint out_diagnostic_id;
layout(std430, binding=4) readonly buffer SourceCenters { vec4 source_centers[]; };
layout(std430, binding=5) readonly buffer SourceRotations { vec4 source_rotations[]; };
layout(std430, binding=6) readonly buffer SourceCamera0 { vec4 source_camera0[]; };
layout(std430, binding=7) readonly buffer SourceCamera1 { vec4 source_camera1[]; };
layout(std430, binding=8) readonly buffer SourceDistortion0 { vec4 source_distortion0[]; };
layout(std430, binding=9) readonly buffer SourceDistortion1 { vec4 source_distortion1[]; };
layout(std430, binding=10) readonly buffer SourcePolygons { vec2 source_polygons[]; };
layout(std430, binding=15) readonly buffer RegionColors { vec4 region_colors[]; };
uniform uint selected_region_slot;
uniform int paint_mode;
uniform int accepted_verified;
uniform float accepted_opacity;
uniform float diagnostic_opacity;
uniform float highlight_opacity;
bool inside_polygon(vec2 point, uint slot, int count) {
    bool inside = false;
    int previous = count-1;
    uint offset = slot*MAX_POLYGON_VERTICES;
    for (int current=0; current<MAX_POLYGON_VERTICES; ++current) {
        if (current >= count) break;
        vec2 a = source_polygons[offset+uint(current)];
        vec2 b = source_polygons[offset+uint(previous)];
        bool crosses = ((a.y > point.y) != (b.y > point.y));
        float denominator = b.y-a.y;
        float x_cross = (b.x-a.x)*(point.y-a.y)
            /(abs(denominator) < 1e-12 ? 1e-12 : denominator)+a.x;
        if (crosses && point.x < x_cross) inside = !inside;
        previous = current;
    }
    return inside;
}
void main() {
    uint slot = v_region_slot;
    vec4 center_count = source_centers[slot];
    vec3 relative = v_local_position-center_count.xyz;
    vec3 c = vec3(
        dot(source_rotations[slot*3u+0u].xyz, relative),
        dot(source_rotations[slot*3u+1u].xyz, relative),
        dot(source_rotations[slot*3u+2u].xyz, relative)
    );
    if (c.z <= 1e-8) discard;
    vec4 camera0 = source_camera0[slot];
    vec4 camera1 = source_camera1[slot];
    vec4 distortion0 = source_distortion0[slot];
    vec4 distortion1 = source_distortion1[slot];
    float x = c.x/c.z;
    float y = c.y/c.z;
    float r2 = x*x+y*y;
    float radial = 1.0+camera1.w*r2+distortion0.x*r2*r2
                 +distortion0.y*r2*r2*r2+distortion0.z*r2*r2*r2*r2;
    float xd = x*radial+2.0*distortion0.w*x*y+distortion1.x*(r2+2.0*x*x);
    float yd = y*radial+distortion0.w*(r2+2.0*y*y)+2.0*distortion1.x*x*y;
    float u = camera0.x*xd+camera1.x*yd+camera0.z;
    float v = camera0.y*yd+camera0.w;
    if (!inside_polygon(vec2(u/camera1.y,v/camera1.z), slot, int(center_count.w))) discard;
    bool selected = slot == selected_region_slot;
    if (selected) out_color = vec4(1.0,0.82,0.05,highlight_opacity);
    else if (paint_mode == 1) out_color = vec4(0.58,0.18,0.92,diagnostic_opacity);
    else {
        vec3 class_color = region_colors[slot].rgb;
        if (accepted_verified == 0) class_color = mix(class_color,vec3(1.0,0.42,0.04),0.25);
        out_color = vec4(class_color,accepted_opacity);
    }
    out_face_id = v_paint_face_id;
    out_accepted_id = paint_mode == 0 ? slot+1u : 0u;
    out_diagnostic_id = paint_mode == 1 ? slot+1u : 0u;
}
"""


def _meshlet_root(mesh: MeshData) -> Path:
    root = mesh.cache_root / "meshlets_512"
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise NativeRendererError(f"meshlet cache is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mesh_sha256") != mesh.mesh_sha256:
        raise NativeRendererError("meshlet cache belongs to another mesh")
    return root


def _material_texture_paths(mesh: MeshData) -> tuple[Path, ...]:
    if mesh.source_obj is None:
        return ()
    try:
        header = mesh.source_obj.read_text(encoding="utf-8", errors="replace")[:16384]
        match = re.search(r"(?m)^mtllib\s+(.+?)\s*$", header)
        if match is None:
            return ()
        mtl = mesh.source_obj.parent / match.group(1).strip()
        current: str | None = None
        textures: dict[str, Path] = {}
        for line in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            if fields[0].casefold() == "newmtl":
                current = fields[1].strip()
            elif fields[0].casefold() == "map_kd" and current:
                textures[current] = (mtl.parent / fields[1].strip()).resolve()
        values = tuple(textures.get(name, Path()) for name in mesh.material_names)
        return values if values and all(path.is_file() for path in values) else ()
    except OSError:
        return ()


class NativeSurfaceRenderer:
    """Qt-owned GL renderer. Normal navigation never reads a framebuffer."""

    def __init__(
        self,
        context,
        mesh: MeshData,
        cameras: dict[str, ViewerCamera],
        regions: dict[str, PaintRegion],
    ) -> None:
        self.ctx = context
        self.mesh = mesh
        self.cameras = cameras
        self.regions = regions
        self.region_ids = tuple(sorted(regions))
        self.base_region_ids = tuple(
            value for value in self.region_ids if not value.startswith("a3u_")
        )
        self.dynamic_region_ids = set(self.region_ids)-set(self.base_region_ids)
        self.region_to_index = {value: index+1 for index, value in enumerate(self.region_ids)}
        self.warning: str | None = None
        self._size: tuple[int, int] | None = None
        self._resources: list[object] = []
        self._paint_resources: dict[tuple[str, str], tuple[object, object, object]] = {}
        self._last_camera: ViewerCamera | None = None
        self.last_visible_meshlets = 0
        self.last_visible_faces = 0
        self.last_visible_paint_regions = 0
        self.textured = False
        self.texture_error: str | None = None
        self.diffuse_texture = None
        self.shade_faces = False
        self.background = "dark"
        self.accepted_opacity = 1.0
        self.diagnostic_opacity = 0.76
        self.highlight_opacity = 1.0
        self.region_colors = {
            region_id: (1.0, 0.176, 0.137)
            for region_id in self.region_ids
        }
        self.region_color_buffer = None
        point_range = self.ctx.info.get(
            "GL_ALIASED_POINT_SIZE_RANGE",
            self.ctx.info.get("GL_POINT_SIZE_RANGE", (1.0, 64.0)),
        )
        try:
            self.camera_point_size_range = (float(point_range[0]), float(point_range[1]))
        except (TypeError, ValueError, IndexError):
            self.camera_point_size_range = (1.0, 64.0)

        extensions = set(getattr(self.ctx, "extensions", set()))
        self.fast_meshlets = {
            "GL_ARB_multi_draw_indirect", "GL_ARB_shader_draw_parameters"
        }.issubset(extensions)
        if not self.fast_meshlets:
            self.warning = (
                "OpenGL meshlet multi-draw extensions are unavailable; using the slower "
                "full-mesh compatibility path."
            )

        self.position_buffer = self.ctx.buffer(
            np.asarray(mesh.positions, dtype=np.float32).tobytes(order="C")
        )
        self._resources.append(self.position_buffer)
        # Texture lookup remains valid even in grey mode. Missing OBJ UVs use
        # one harmless placeholder entry and material layer zero.
        texcoords = (
            np.asarray(mesh.texcoords, dtype=np.float32)
            if mesh.texcoords is not None and len(mesh.texcoords)
            else np.zeros((1, 2), dtype=np.float32)
        )
        face_uv = (
            np.asarray(mesh.face_texcoords, dtype=np.uint32).copy()
            if mesh.face_texcoords is not None and len(mesh.face_texcoords) == len(mesh.faces)
            else np.zeros((len(mesh.faces), 3), dtype=np.uint32)
        )
        face_uv[face_uv >= len(texcoords)] = 0
        material_ids = (
            np.asarray(mesh.face_material_ids, dtype=np.uint32)
            if mesh.face_material_ids is not None and len(mesh.face_material_ids) == len(mesh.faces)
            else np.zeros(len(mesh.faces), dtype=np.uint32)
        )
        self.texture_coordinate_buffer = self.ctx.buffer(texcoords.tobytes(order="C"))
        self.face_texture_coordinate_buffer = self.ctx.buffer(face_uv.tobytes(order="C"))
        self.face_material_buffer = self.ctx.buffer(material_ids.tobytes(order="C"))
        self.texture_coordinate_buffer.bind_to_storage_buffer(12)
        self.face_texture_coordinate_buffer.bind_to_storage_buffer(13)
        self.face_material_buffer.bind_to_storage_buffer(14)
        self._resources.extend((
            self.texture_coordinate_buffer, self.face_texture_coordinate_buffer,
            self.face_material_buffer,
        ))
        root = _meshlet_root(mesh)
        self.meshlet_centers = np.load(root / "centers_local.npy", mmap_mode="r")
        self.meshlet_radii = np.load(root / "radii_m.npy", mmap_mode="r")
        self.meshlet_commands = np.load(root / "indirect_commands.npy", mmap_mode="r")

        if self.fast_meshlets:
            ordered_faces = np.load(root / "ordered_faces.npy", mmap_mode="r")
            original_ids = np.load(root / "original_face_ids.npy", mmap_mode="r")
            offsets = np.load(root / "offsets.npy", mmap_mode="r")
            self.bridge_index_buffer = self.ctx.buffer(
                np.asarray(ordered_faces, dtype=np.uint32).tobytes(order="C")
            )
            self.original_face_buffer = self.ctx.buffer(
                np.asarray(original_ids, dtype=np.uint32).tobytes(order="C")
            )
            self.meshlet_offset_buffer = self.ctx.buffer(
                np.asarray(offsets, dtype=np.uint32).tobytes(order="C")
            )
            self.visible_meshlet_buffer = self.ctx.buffer(
                reserve=max(4, int(len(self.meshlet_commands)*4))
            )
            self.original_face_buffer.bind_to_storage_buffer(0)
            self.meshlet_offset_buffer.bind_to_storage_buffer(1)
            self.visible_meshlet_buffer.bind_to_storage_buffer(2)
            self.indirect_buffer = self.ctx.buffer(
                reserve=max(16, int(len(self.meshlet_commands)*16))
            )
            self.position_buffer.bind_to_storage_buffer(17)
            self.bridge_index_buffer.bind_to_storage_buffer(18)
            geometry = None
            self._resources.extend((
                self.bridge_index_buffer, self.original_face_buffer,
                self.meshlet_offset_buffer, self.visible_meshlet_buffer,
                self.indirect_buffer,
            ))
        else:
            self.bridge_index_buffer = self.ctx.buffer(
                np.asarray(mesh.faces, dtype=np.uint32).tobytes(order="C")
            )
            self.original_face_buffer = self.meshlet_offset_buffer = None
            self.visible_meshlet_buffer = self.indirect_buffer = None
            geometry = _BRIDGE_GEOMETRY_FALLBACK
            self._resources.append(self.bridge_index_buffer)

        bridge_shaders = {
            "vertex_shader": (
                _BRIDGE_VERTEX_SHADER_DIRECT
                if self.fast_meshlets else _TARGET_VERTEX_SHADER
            ),
            "fragment_shader": _BRIDGE_FRAGMENT_SHADER,
        }
        if geometry is not None:
            bridge_shaders["geometry_shader"] = geometry
        self.bridge_program = self.ctx.program(**bridge_shaders)
        self.bridge_program["use_textures"].value = False
        self.bridge_program["shade_faces"].value = False
        self.bridge_program["diffuse_textures"].value = 0
        self.accepted_program = self.ctx.program(
            vertex_shader=_TARGET_VERTEX_SHADER,
            geometry_shader=_PAINT_GEOMETRY_SHADER,
            fragment_shader=_PAINT_FRAGMENT_TEMPLATE,
        )
        self.diagnostic_program = self.ctx.program(
            vertex_shader=_TARGET_VERTEX_SHADER,
            geometry_shader=_PAINT_GEOMETRY_SHADER,
            fragment_shader=_PAINT_FRAGMENT_TEMPLATE,
        )
        self.batch_paint = False
        self.paint_batches: dict[str, dict[str, object]] = {}
        if self.fast_meshlets:
            try:
                self.batch_paint_program = self.ctx.program(
                    vertex_shader=_TARGET_VERTEX_SHADER_FAST,
                    geometry_shader=_BATCH_PAINT_GEOMETRY_SHADER,
                    fragment_shader=_BATCH_PAINT_FRAGMENT_SHADER,
                )
                self._build_paint_batches()
                self.batch_paint = True
            except Exception:
                # The exact per-region path is still direct-to-Qt and is the
                # compatibility fallback for unusual GL shader limits.
                self.batch_paint_program = None
        self.direct_prediction_paint = False
        self.direct_region_ranges: dict[str, tuple[int, int]] = {}
        self._direct_visible_state: bytes | None = None
        direct_positions: list[np.ndarray] = []
        direct_faces: list[np.ndarray] = []
        direct_slots: list[np.ndarray] = []
        direct_vertex_offset = 0
        for slot, region_id in enumerate(self.region_ids):
            region = self.regions[region_id]
            if not len(region.surface_cell_triangles_local):
                continue
            triangles, visualization_face_ids = prediction_surface_visualization(
                self.mesh, region
            )
            if not len(triangles):
                continue
            vertex_count = len(triangles)*3
            self.direct_region_ranges[region_id] = (
                direct_vertex_offset, vertex_count
            )
            direct_vertex_offset += vertex_count
            direct_positions.append(triangles.reshape(-1, 3))
            direct_faces.append(np.repeat(
                visualization_face_ids, 3
            ))
            direct_slots.append(np.full(len(triangles)*3, slot, dtype=np.uint32))
        if direct_positions:
            if self.region_color_buffer is None:
                colors = np.ones((len(self.region_ids), 4), dtype=np.float32)
                for slot, region_id in enumerate(self.region_ids):
                    colors[slot, :3] = self.region_colors.get(
                        region_id, (0.5, 0.5, 0.5)
                    )
                self.region_color_buffer = self.ctx.buffer(colors.tobytes(order="C"))
                self.region_color_buffer.bind_to_storage_buffer(15)
                self._resources.append(self.region_color_buffer)
            self.direct_paint_program = self.ctx.program(
                vertex_shader=_DIRECT_PAINT_VERTEX_SHADER,
                fragment_shader=_DIRECT_PAINT_FRAGMENT_SHADER,
            )
            self.direct_position_buffer = self.ctx.buffer(
                np.concatenate(direct_positions).tobytes(order="C")
            )
            self.direct_face_buffer = self.ctx.buffer(
                np.concatenate(direct_faces).tobytes(order="C")
            )
            self.direct_slot_buffer = self.ctx.buffer(
                np.concatenate(direct_slots).tobytes(order="C")
            )
            self.direct_visible_buffer = self.ctx.buffer(
                np.zeros(len(self.region_ids), dtype=np.uint32).tobytes()
            )
            self.direct_paint_vao = self.ctx.vertex_array(
                self.direct_paint_program,
                [
                    (self.direct_position_buffer, "3f", "in_position"),
                    (self.direct_slot_buffer, "1u", "in_region_slot"),
                    (self.direct_face_buffer, "1u", "in_face_id"),
                ],
            )
            self._resources.extend((
                self.direct_paint_program, self.direct_position_buffer,
                self.direct_face_buffer, self.direct_slot_buffer,
                self.direct_visible_buffer, self.direct_paint_vao,
            ))
            self.direct_prediction_paint = True
        self.point_program = self.ctx.program(
            vertex_shader=_TARGET_VERTEX_SHADER,
            fragment_shader=_POINT_FRAGMENT_SHADER,
        )
        self.presentation_program = self.ctx.program(
            vertex_shader=_PRESENT_VERTEX_SHADER,
            fragment_shader=_PRESENT_FRAGMENT_SHADER,
        )
        self.presentation_program["frame_texture"].value = 1
        self.presentation_vao = self.ctx.vertex_array(self.presentation_program, [])
        self.bridge_vao = (
            self.ctx.vertex_array(self.bridge_program, [])
            if self.fast_meshlets else
            self.ctx.vertex_array(
                self.bridge_program,
                [(self.position_buffer, "3f", "in_position")],
                index_buffer=self.bridge_index_buffer,
                index_element_size=4,
            )
        )
        self.camera_ids = tuple(sorted(
            camera_id for camera_id, camera in cameras.items() if camera.calibrated
        ))
        centers = np.asarray([
            cameras[camera_id].center_world-mesh.origin_world for camera_id in self.camera_ids
        ], dtype=np.float32)
        self.camera_center_buffer = self.ctx.buffer(centers.tobytes(order="C"))
        self.camera_center_vao = self.ctx.vertex_array(
            self.point_program,
            [(self.camera_center_buffer, "3f", "in_position")],
        )
        self._resources.extend((
            self.bridge_program, self.accepted_program,
            self.diagnostic_program, self.point_program, self.presentation_program,
            self.presentation_vao, self.bridge_vao,
            self.camera_center_buffer, self.camera_center_vao,
        ))
        if self.batch_paint and self.batch_paint_program not in self._resources:
            self._resources.append(self.batch_paint_program)

    def set_textured(self, enabled: bool) -> bool:
        """Lazily load immutable OBJ diffuse textures into a GPU array."""
        if not enabled:
            self.textured = False
            self.bridge_program["use_textures"].value = False
            return True
        if self.diffuse_texture is None:
            paths = _material_texture_paths(self.mesh)
            if not paths:
                self.texture_error = "mesh MTL/diffuse textures are unavailable"
                return False
            try:
                from PIL import Image
                images = []
                target_size = None
                for path in paths:
                    with Image.open(path) as source:
                        image = source.convert("RGB")
                        if target_size is None:
                            scale = min(1.0, 4096.0/max(image.size))
                            target_size = (
                                max(1, round(image.width*scale)),
                                max(1, round(image.height*scale)),
                            )
                        if image.size != target_size:
                            image = image.resize(target_size, Image.Resampling.LANCZOS)
                        images.append(np.asarray(image, dtype=np.uint8))
                width, height = target_size
                self.diffuse_texture = self.ctx.texture_array(
                    (width, height, len(images)), 3,
                    np.ascontiguousarray(images).tobytes(order="C"),
                )
                self.diffuse_texture.build_mipmaps()
                self.diffuse_texture.filter = (
                    self.ctx.LINEAR_MIPMAP_LINEAR, self.ctx.LINEAR
                )
                self.diffuse_texture.use(location=0)
                self._resources.append(self.diffuse_texture)
            except Exception as exc:
                self.texture_error = f"cannot load mesh textures: {exc}"
                return False
        self.diffuse_texture.use(location=0)
        self.textured = True
        self.bridge_program["use_textures"].value = True
        return True

    def texture_paths(self) -> tuple[Path, ...]:
        return _material_texture_paths(self.mesh)

    def release_texture(self) -> None:
        if self.diffuse_texture is not None:
            self.diffuse_texture.release()
            if self.diffuse_texture in self._resources:
                self._resources.remove(self.diffuse_texture)
            self.diffuse_texture = None
        self.textured = False
        self.bridge_program["use_textures"].value = False

    def begin_texture_upload(self, width: int, height: int, layers: int) -> None:
        if self.diffuse_texture is not None:
            self.diffuse_texture.release()
            if self.diffuse_texture in self._resources:
                self._resources.remove(self.diffuse_texture)
        self.diffuse_texture = self.ctx.texture_array((width, height, layers), 3)
        self._resources.append(self.diffuse_texture)

    def upload_texture_layer(self, layer: int, width: int, height: int, data: bytes) -> None:
        if self.diffuse_texture is None:
            raise NativeRendererError("texture upload was not initialized")
        self.diffuse_texture.write(data, viewport=(0, 0, layer, width, height, 1), alignment=1)

    def finish_texture_upload(self) -> None:
        if self.diffuse_texture is None:
            raise NativeRendererError("texture upload was not initialized")
        self.diffuse_texture.build_mipmaps()
        self.diffuse_texture.filter = (self.ctx.LINEAR_MIPMAP_LINEAR, self.ctx.LINEAR)
        self.diffuse_texture.use(location=0)
        self.textured = True
        self.bridge_program["use_textures"].value = True

    def set_render_options(
        self, *, shade_faces: bool, background: str,
        accepted_opacity: float, diagnostic_opacity: float, highlight_opacity: float,
    ) -> None:
        self.shade_faces = bool(shade_faces)
        self.background = background if background in {"dark", "black", "light"} else "dark"
        self.accepted_opacity = float(np.clip(accepted_opacity, 0.0, 1.0))
        self.diagnostic_opacity = float(np.clip(diagnostic_opacity, 0.0, 1.0))
        self.highlight_opacity = float(np.clip(highlight_opacity, 0.0, 1.0))
        self.bridge_program["shade_faces"].value = self.shade_faces

    def set_region_colors(self, class_colors: dict[int, tuple[int, int, int]]) -> None:
        self.region_colors = {
            region_id: tuple(
                float(value)/255.0
                for value in class_colors.get(region.class_id, (128, 128, 128))
            )
            for region_id, region in self.regions.items()
        }
        if self.region_color_buffer is not None:
            array = np.ones((len(self.region_ids), 4), dtype=np.float32)
            for slot, region_id in enumerate(self.region_ids):
                array[slot, :3] = self.region_colors.get(region_id, (0.5, 0.5, 0.5))
            self.region_color_buffer.orphan(array.nbytes)
            self.region_color_buffer.write(array.tobytes(order="C"))
            self.region_color_buffer.bind_to_storage_buffer(15)

    def camera_point_diameter(self, logical_pixels: float, device_pixel_ratio: float) -> float:
        requested = float(logical_pixels)*float(device_pixel_ratio)
        low, high = self.camera_point_size_range
        return float(np.clip(requested, low, high))

    def _build_paint_batches(self) -> None:
        count = len(self.region_ids)
        centers = np.zeros((count, 4), dtype=np.float32)
        rotations = np.zeros((count*3, 4), dtype=np.float32)
        camera0 = np.zeros((count, 4), dtype=np.float32)
        camera1 = np.zeros((count, 4), dtype=np.float32)
        distortion0 = np.zeros((count, 4), dtype=np.float32)
        distortion1 = np.zeros((count, 4), dtype=np.float32)
        polygons = np.zeros((count*64, 2), dtype=np.float32)
        for slot, region_id in enumerate(self.region_ids):
            region = self.regions[region_id]
            source = self.cameras.get(region.source_camera_id)
            if source is None:
                continue
            centers[slot, :3] = source.center_world-self.mesh.origin_world
            centers[slot, 3] = len(region.normalized_polygon)
            rotations[slot*3:slot*3+3, :3] = source.world_to_camera_rotation
            camera0[slot] = (source.fx, source.fy, source.cx, source.cy)
            camera1[slot] = (source.skew, source.width, source.height, source.k1)
            distortion0[slot] = (source.k2, source.k3, source.k4, source.t1)
            distortion1[slot, 0] = source.t2
            polygons[slot*64:slot*64+len(region.normalized_polygon)] = region.normalized_polygon
        self.paint_config_buffers = []
        for binding, array in enumerate(
            (centers, rotations, camera0, camera1, distortion0, distortion1, polygons), start=4
        ):
            buffer = self.ctx.buffer(array.tobytes(order="C"))
            buffer.bind_to_storage_buffer(binding)
            self.paint_config_buffers.append(buffer)
        self._resources.extend(self.paint_config_buffers)
        colors = np.ones((count, 4), dtype=np.float32)
        for slot, region_id in enumerate(self.region_ids):
            colors[slot, :3] = self.region_colors.get(region_id, (0.5, 0.5, 0.5))
        self.region_color_buffer = self.ctx.buffer(colors.tobytes(order="C"))
        self.region_color_buffer.bind_to_storage_buffer(15)
        self._resources.append(self.region_color_buffer)
        for kind in ("accepted", "diagnostic"):
            offsets = np.zeros(count, dtype=np.uint32)
            face_parts = []
            index_parts = []
            commands = []
            slots = []
            face_offset = 0
            index_offset = 0
            for slot, region_id in enumerate(self.region_ids):
                if region_id not in self.base_region_ids:
                    continue
                region = self.regions[region_id]
                if len(region.surface_cell_triangles_local):
                    continue
                face_ids = (
                    region.accepted_face_ids if kind == "accepted"
                    else region.diagnostic_face_ids
                )
                offsets[slot] = face_offset
                if not len(face_ids):
                    continue
                faces = np.asarray(face_ids, dtype=np.uint32)
                face_parts.append(faces)
                index_parts.append(np.asarray(self.mesh.faces[faces], dtype=np.uint32))
                commands.append((len(faces)*3, 1, index_offset, 0, slot))
                slots.append(slot)
                face_offset += len(faces)
                index_offset += len(faces)*3
            all_faces = np.concatenate(face_parts) if face_parts else np.empty(0, np.uint32)
            all_indices = np.concatenate(index_parts) if index_parts else np.empty((0, 3), np.uint32)
            static_commands = np.asarray(commands, dtype=np.uint32).reshape(-1, 5)
            index_buffer = self.ctx.buffer(all_indices.tobytes(order="C"))
            face_buffer = self.ctx.buffer(all_faces.tobytes(order="C"))
            offset_buffer = self.ctx.buffer(offsets.tobytes(order="C"))
            indirect = self.ctx.buffer(reserve=max(20, int(static_commands.nbytes)))
            vao = self.ctx.vertex_array(
                self.batch_paint_program,
                [(self.position_buffer, "3f", "in_position")],
                index_buffer=index_buffer, index_element_size=4,
            )
            self.paint_batches[kind] = {
                "commands": static_commands,
                "slots": np.asarray(slots, dtype=np.uint32),
                "index": index_buffer, "faces": face_buffer, "offsets": offset_buffer,
                "indirect": indirect, "vao": vao,
            }
            self._resources.extend((index_buffer, face_buffer, offset_buffer, indirect, vao))

    def refresh_dynamic_region(self, region_id: str) -> None:
        """Refresh one reviewer-created paint batch without touching immutable base paint."""
        if region_id not in self.regions or not region_id.startswith("a3u_"):
            return
        if region_id not in self.region_to_index:
            self.region_ids = (*self.region_ids, region_id)
            self.region_to_index[region_id] = len(self.region_ids)
        self.dynamic_region_ids.add(region_id)
        for kind in ("accepted", "diagnostic"):
            resources = self._paint_resources.pop((region_id, kind), None)
            if resources:
                for resource in resources:
                    try: resource.release()
                    except Exception: pass
                    if resource in self._resources: self._resources.remove(resource)

    def refresh_paint_regions(self) -> None:
        """Compatibility wrapper; only dynamic reviewer paint is mutable."""
        for region_id in tuple(self.regions):
            if region_id.startswith("a3u_"):
                self.refresh_dynamic_region(region_id)

    def _release_framebuffer(self) -> None:
        for name in (
            "present_framebuffer", "framebuffer", "depth_texture",
            "diagnostic_texture", "accepted_texture", "face_texture", "color_texture",
        ):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()
                setattr(self, name, None)
        self._size = None

    def _ensure_framebuffer(self, width: int, height: int) -> None:
        if self._size == (width, height):
            return
        self._release_framebuffer()
        self.color_texture = self.ctx.texture((width, height), 4, dtype="f1")
        self.color_texture.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        self.face_texture = self.ctx.texture((width, height), 1, dtype="u4")
        self.accepted_texture = self.ctx.texture((width, height), 1, dtype="u4")
        self.diagnostic_texture = self.ctx.texture((width, height), 1, dtype="u4")
        self.depth_texture = self.ctx.depth_texture((width, height))
        self.framebuffer = self.ctx.framebuffer(
            color_attachments=[
                self.color_texture, self.face_texture, self.accepted_texture,
                self.diagnostic_texture,
            ],
            depth_attachment=self.depth_texture,
        )
        # Qt owns a one-color-attachment FBO. Blit through an equally shaped
        # view instead of asking ModernGL to copy the five-attachment pick FBO.
        self.present_framebuffer = self.ctx.framebuffer(
            color_attachments=[self.color_texture]
        )
        self._size = (width, height)

    def _set_target(self, program, camera: ViewerCamera, near: float, far: float) -> None:
        center_local = camera.center_world-self.mesh.origin_world
        for name, value in {
            "target_center_local": tuple(center_local.astype(float)),
            "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
            "skew": camera.skew, "image_width": float(camera.width),
            "target_k1": camera.k1, "target_k2": camera.k2,
            "target_k3": camera.k3, "target_k4": camera.k4,
            "target_t1": camera.t1, "target_t2": camera.t2,
            "target_maximum_normalized_radius": maximum_valid_normalized_radius(camera),
            "image_height": float(camera.height), "near_plane": near, "far_plane": far,
            "point_size": 1.0,
        }.items():
            if name in program:
                program[name].value = value
        program["target_rotation"].write(
            np.asarray(camera.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )

    @staticmethod
    def _sphere_visible(
        centers: np.ndarray,
        radii: np.ndarray,
        camera: ViewerCamera,
        origin_world: np.ndarray,
        near: float,
        far: float,
    ) -> np.ndarray:
        relative = np.asarray(centers, dtype=np.float64)-(
            np.asarray(camera.center_world, dtype=np.float64)-origin_world
        )
        points = relative @ np.asarray(camera.world_to_camera_rotation, dtype=np.float64).T
        radius = np.asarray(radii, dtype=np.float64)
        z = points[:, 2]
        valid = (z+radius >= near) & (z-radius <= far)
        safe = np.maximum(z, near)
        x_limit = np.maximum(camera.cx, camera.width-camera.cx) / max(camera.fx, 1e-9)
        y_limit = np.maximum(camera.cy, camera.height-camera.cy) / max(camera.fy, 1e-9)
        valid &= np.abs(points[:, 0]) <= safe*x_limit+radius*1.5
        valid &= np.abs(points[:, 1]) <= safe*y_limit+radius*1.5
        return valid

    def _draw_bridge(self, camera: ViewerCamera, near: float, far: float) -> None:
        self._set_target(self.bridge_program, camera, near, far)
        if not self.fast_meshlets:
            self.last_visible_meshlets = len(self.meshlet_commands)
            self.last_visible_faces = len(self.mesh.faces)
            self.bridge_vao.render(mode=self.ctx.TRIANGLES)
            return
        visible = self._sphere_visible(
            self.meshlet_centers, self.meshlet_radii, camera, self.mesh.origin_world, near, far
        )
        visible_ids = np.flatnonzero(visible).astype(np.uint32)
        commands = np.asarray(self.meshlet_commands[visible_ids], dtype=np.uint32)
        if not len(commands):
            self.last_visible_meshlets = 0
            self.last_visible_faces = 0
            return
        self.last_visible_meshlets = len(commands)
        self.last_visible_faces = int(np.asarray(commands[:, 0], dtype=np.uint64).sum())//3
        self.original_face_buffer.bind_to_storage_buffer(0)
        self.position_buffer.bind_to_storage_buffer(17)
        self.bridge_index_buffer.bind_to_storage_buffer(18)
        # ModernGL's render_indirect API always issues indexed five-word
        # commands.  This bridge path intentionally has no index buffer because
        # gl_VertexID addresses the ordered-face storage buffer directly.
        # Coalesce adjacent visible meshlets and issue supported array draws.
        ranges: list[list[int]] = []
        for count, _instances, first, _base_vertex, _base_instance in commands:
            first_value, count_value = int(first), int(count)
            if ranges and first_value == ranges[-1][0]+ranges[-1][1]:
                ranges[-1][1] += count_value
            else:
                ranges.append([first_value, count_value])
        for first, count in ranges:
            self.bridge_vao.render(
                mode=self.ctx.TRIANGLES, vertices=count, first=first
            )

    def _paint_vao(self, region: PaintRegion, *, diagnostic: bool):
        kind = "diagnostic" if diagnostic else "accepted"
        key = (region.region_id, kind)
        cached = self._paint_resources.get(key)
        if cached is not None:
            return cached[2]
        face_ids = region.diagnostic_face_ids if diagnostic else region.accepted_face_ids
        indices = np.asarray(self.mesh.faces[face_ids], dtype=np.uint32)
        index_buffer = self.ctx.buffer(indices.tobytes(order="C"))
        face_id_buffer = self.ctx.buffer(np.asarray(face_ids, dtype=np.uint32).tobytes(order="C"))
        program = self.diagnostic_program if diagnostic else self.accepted_program
        vao = self.ctx.vertex_array(
            program, [(self.position_buffer, "3f", "in_position")],
            index_buffer=index_buffer, index_element_size=4,
        )
        self._paint_resources[key] = (index_buffer, face_id_buffer, vao)
        return vao

    def _draw_region(
        self,
        region: PaintRegion,
        camera: ViewerCamera,
        near: float,
        far: float,
        *,
        diagnostic: bool,
        selected: bool,
        verified: bool,
    ) -> None:
        if len(region.surface_cell_triangles_local):
            return
        face_ids = region.diagnostic_face_ids if diagnostic else region.accepted_face_ids
        if not len(face_ids) or region.source_camera_id not in self.cameras:
            return
        source = self.cameras[region.source_camera_id]
        program = self.diagnostic_program if diagnostic else self.accepted_program
        self._set_target(program, camera, near, far)
        program["source_center_local"].value = tuple(
            (source.center_world-self.mesh.origin_world).astype(float)
        )
        program["source_rotation"].write(
            np.asarray(source.world_to_camera_rotation.T, dtype=np.float32).tobytes()
        )
        color = (
            (1.0, 0.82, 0.05, self.highlight_opacity) if selected else
            ((0.58, 0.18, 0.92, self.diagnostic_opacity) if diagnostic else
             (*self.region_colors.get(region.region_id, (0.5, 0.5, 0.5)), self.accepted_opacity))
        )
        for name, value in {
            "source_fx": source.fx, "source_fy": source.fy,
            "source_cx": source.cx, "source_cy": source.cy, "source_skew": source.skew,
            "source_width": float(source.width), "source_height": float(source.height),
            "source_k1": source.k1, "source_k2": source.k2,
            "source_k3": source.k3, "source_k4": source.k4,
            "source_t1": source.t1, "source_t2": source.t2,
            "polygon_count": len(region.normalized_polygon),
            "paint_color": color,
            "paint_accepted_index": (
                0 if diagnostic else self.region_to_index[region.region_id]
            ),
            "paint_diagnostic_index": (
                self.region_to_index[region.region_id] if diagnostic else 0
            ),
        }.items():
            program[name].value = value
        padded = np.zeros((64, 2), dtype=np.float32)
        padded[:len(region.normalized_polygon)] = region.normalized_polygon
        program["source_polygon"].write(padded.tobytes(order="C"))
        vao = self._paint_vao(region, diagnostic=diagnostic)
        self._paint_resources[
            (region.region_id, "diagnostic" if diagnostic else "accepted")
        ][1].bind_to_storage_buffer(3)
        vao.render(mode=self.ctx.TRIANGLES)

    def _visible_region_ids(
        self, region_ids: Iterable[str], camera: ViewerCamera, near: float, far: float
    ) -> tuple[str, ...]:
        ids = tuple(sorted(set(region_ids)))
        if not ids:
            return ()
        centers = np.asarray([self.regions[value].bounds_local.mean(axis=0) for value in ids])
        radii = np.asarray([
            0.5*np.linalg.norm(np.ptp(self.regions[value].bounds_local, axis=0)) for value in ids
        ])
        visible = self._sphere_visible(centers, radii, camera, self.mesh.origin_world, near, far)
        return tuple(value for value, keep in zip(ids, visible) if keep)

    def _draw_paint_batch(
        self,
        kind: str,
        visible_region_ids: Iterable[str],
        camera: ViewerCamera,
        near: float,
        far: float,
        *,
        selected_region_id: str | None,
        accepted_verified: bool,
    ) -> None:
        batch = self.paint_batches[kind]
        visible_slots = np.asarray([
            self.region_to_index[value]-1 for value in visible_region_ids
        ], dtype=np.uint32)
        if not len(visible_slots):
            return
        slots = batch["slots"]
        keep = np.isin(slots, visible_slots, assume_unique=True)
        commands = np.asarray(batch["commands"][keep], dtype=np.uint32)
        if not len(commands):
            return
        indirect = batch["indirect"]
        indirect.orphan(max(20, commands.nbytes))
        indirect.write(commands.tobytes(order="C"))
        for binding, buffer in enumerate(self.paint_config_buffers, start=4):
            buffer.bind_to_storage_buffer(binding)
        if self.region_color_buffer is not None:
            self.region_color_buffer.bind_to_storage_buffer(15)
        batch["faces"].bind_to_storage_buffer(3)
        batch["offsets"].bind_to_storage_buffer(11)
        program = self.batch_paint_program
        self._set_target(program, camera, near, far)
        program["paint_mode"].value = 1 if kind == "diagnostic" else 0
        program["accepted_verified"].value = int(accepted_verified)
        program["accepted_opacity"].value = self.accepted_opacity
        program["diagnostic_opacity"].value = self.diagnostic_opacity
        program["highlight_opacity"].value = self.highlight_opacity
        program["selected_region_slot"].value = (
            self.region_to_index[selected_region_id]-1
            if selected_region_id in self.region_to_index else 0xFFFFFFFF
        )
        batch["vao"].render_indirect(
            indirect, mode=self.ctx.TRIANGLES, count=len(commands)
        )

    def _draw_direct_prediction_paint(
        self,
        visible_region_ids: Iterable[str],
        camera: ViewerCamera,
        near: float,
        far: float,
        *,
        selected_region_id: str | None,
        accepted_verified: bool,
    ) -> None:
        if not self.direct_prediction_paint:
            return
        visible = np.zeros(len(self.region_ids), dtype=np.uint32)
        for region_id in visible_region_ids:
            if region_id in self.region_to_index:
                visible[self.region_to_index[region_id]-1] = 1
        if not np.any(visible):
            return
        visible_state = visible.tobytes(order="C")
        if visible_state != getattr(self, "_direct_visible_state", None):
            self.direct_visible_buffer.orphan(visible.nbytes)
            self.direct_visible_buffer.write(visible_state)
            self._direct_visible_state = visible_state
        self.direct_visible_buffer.bind_to_storage_buffer(16)
        if self.region_color_buffer is not None:
            self.region_color_buffer.bind_to_storage_buffer(15)
        program = self.direct_paint_program
        self._set_target(program, camera, near, far)
        program["selected_region_slot"].value = (
            self.region_to_index[selected_region_id]-1
            if selected_region_id in self.region_to_index else 0xFFFFFFFF
        )
        program["accepted_opacity"].value = self.accepted_opacity
        program["highlight_opacity"].value = self.highlight_opacity
        program["accepted_verified"].value = int(accepted_verified)
        ranges = sorted([
            self.direct_region_ranges[region_id]
            for region_id in visible_region_ids
            if region_id in self.direct_region_ranges
        ])
        # Expanded prediction surface triangles are contiguous per region.
        # Merge adjacent visible regions and submit only those ranges instead
        # of drawing and fragment-discarding the complete project buffer.
        coalesced: list[list[int]] = []
        for first, count in ranges:
            if coalesced and first <= coalesced[-1][0]+coalesced[-1][1]:
                end = max(first+count, coalesced[-1][0]+coalesced[-1][1])
                coalesced[-1][1] = end-coalesced[-1][0]
            else:
                coalesced.append([first, count])
        for first, count in coalesced:
            self.direct_paint_vao.render(
                mode=self.ctx.TRIANGLES, vertices=count, first=first
            )

    def _present(
        self, qt_framebuffer_id: int, presentation_size: tuple[int, int]
    ) -> None:
        """Present at the widget size, scaling an optional low-resolution frame."""
        qt_framebuffer = self.ctx.detect_framebuffer(glo=int(qt_framebuffer_id))
        if presentation_size == self._size:
            self.ctx.copy_framebuffer(qt_framebuffer, self.present_framebuffer)
            return
        qt_framebuffer.use()
        qt_framebuffer.viewport = (0, 0, *presentation_size)
        self.ctx.disable(self.ctx.DEPTH_TEST)
        self.ctx.disable(self.ctx.BLEND)
        self.color_texture.use(location=1)
        self.presentation_vao.render(mode=self.ctx.TRIANGLES, vertices=3)

    def render(
        self,
        camera: ViewerCamera,
        qt_framebuffer_id: int,
        *,
        presentation_size: tuple[int, int] | None = None,
        accepted_region_ids: Iterable[str],
        diagnostic_region_ids: Iterable[str],
        selected_region_id: str | None,
        highlight_selected: bool = True,
        accepted_verified: bool = True,
        show_camera_centers: bool = False,
        camera_point_size: float = 5.0,
        near: float = 0.05,
        far: float = 1500.0,
    ) -> None:
        self._ensure_framebuffer(camera.width, camera.height)
        self.framebuffer.use()
        clear = {
            "dark": (0.035, 0.045, 0.055), "black": (0.0, 0.0, 0.0),
            "light": (0.82, 0.84, 0.86),
        }[self.background]
        # This framebuffer mixes normalized colour and unsigned-integer pick
        # attachments.  A non-zero mixed clear can place the IEEE-754 bit
        # pattern of the visual background colour in the integer attachments
        # on some drivers (for example 0.1f -> 0x3DCCCCCD).  Clear the complete
        # MRT to bitwise zero first, then clear only the colour-only view to the
        # requested visual background.
        self.framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.present_framebuffer.clear(*clear, 1.0)
        self.framebuffer.use()
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.ctx.disable(self.ctx.CULL_FACE)
        self.ctx.depth_mask = True
        self.ctx.depth_func = "<"
        self._draw_bridge(camera, near, far)

        self.ctx.depth_mask = False
        self.ctx.depth_func = "<="
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
        visible_diagnostics = self._visible_region_ids(
            diagnostic_region_ids, camera, near, far
        )
        visible_accepted = self._visible_region_ids(accepted_region_ids, camera, near, far)
        self.last_visible_paint_regions = len(visible_diagnostics)+len(visible_accepted)
        selected_for_draw = selected_region_id if highlight_selected else None
        self._draw_direct_prediction_paint(
            visible_accepted, camera, near, far,
            selected_region_id=selected_for_draw,
            accepted_verified=accepted_verified,
        )
        if self.batch_paint:
            self._draw_paint_batch(
                "diagnostic", visible_diagnostics, camera, near, far,
                selected_region_id=selected_for_draw,
                accepted_verified=accepted_verified,
            )
            for region_id in visible_diagnostics:
                if region_id in self.dynamic_region_ids:
                    self._draw_region(
                        self.regions[region_id], camera, near, far, diagnostic=True,
                        selected=selected_for_draw == region_id, verified=accepted_verified,
                    )
            for region_id in visible_accepted:
                if region_id in self.dynamic_region_ids:
                    self._draw_region(
                        self.regions[region_id], camera, near, far, diagnostic=False,
                        selected=selected_for_draw == region_id, verified=accepted_verified,
                    )
            self._draw_paint_batch(
                "accepted", visible_accepted, camera, near, far,
                selected_region_id=selected_for_draw,
                accepted_verified=accepted_verified,
            )
        else:
            for region_id in visible_diagnostics:
                self._draw_region(
                    self.regions[region_id], camera, near, far, diagnostic=True,
                    selected=selected_for_draw == region_id,
                    verified=accepted_verified,
                )
            for region_id in visible_accepted:
                self._draw_region(
                    self.regions[region_id], camera, near, far, diagnostic=False,
                    selected=selected_for_draw == region_id,
                    verified=accepted_verified,
                )
        if show_camera_centers and self.camera_ids:
            self._set_target(self.point_program, camera, near, far)
            self.point_program["point_size"].value = float(camera_point_size)
            self.point_program["point_color"].value = (0.1, 0.82, 1.0, 1.0)
            self.ctx.enable(self.ctx.PROGRAM_POINT_SIZE)
            self.camera_center_vao.render(mode=self.ctx.POINTS)
        self.ctx.disable(self.ctx.BLEND)
        self.ctx.depth_mask = True
        self._present(
            qt_framebuffer_id,
            presentation_size or (camera.width, camera.height),
        )
        self._last_camera = camera

    def pick(self, x: int, y_top: int, *, radius: int = 1) -> NativePick:
        if self._size is None:
            return NativePick(None, None, None, None)
        width, height = self._size
        x0 = max(0, min(width-1, int(x))-radius)
        y_center = height-1-max(0, min(height-1, int(y_top)))
        y0 = max(0, y_center-radius)
        x1 = min(width, x0+2*radius+1)
        y1 = min(height, y0+2*radius+1)
        size = (x1-x0, y1-y0)
        if size[0] <= 0 or size[1] <= 0:
            return NativePick(None, None, None, None)
        viewport = (x0, y0, size[0], size[1])
        faces = np.frombuffer(
            self.framebuffer.read(viewport=viewport, components=1, attachment=1, dtype="u4", alignment=1),
            dtype=np.uint32,
        ).reshape(size[1], size[0])
        accepted = np.frombuffer(
            self.framebuffer.read(viewport=viewport, components=1, attachment=2, dtype="u4", alignment=1),
            dtype=np.uint32,
        ).reshape(size[1], size[0])
        diagnostic = np.frombuffer(
            self.framebuffer.read(viewport=viewport, components=1, attachment=3, dtype="u4", alignment=1),
            dtype=np.uint32,
        ).reshape(size[1], size[0])
        yy, xx = np.indices(faces.shape)
        center_x = min(radius, faces.shape[1]-1)
        center_y = min(radius, faces.shape[0]-1)
        distance = (xx-center_x)**2+(yy-center_y)**2
        valid = (faces > 0) & (faces <= len(self.mesh.faces))
        if not np.any(valid):
            return NativePick(None, None, None, None)
        # Accepted evidence wins, then diagnostics, then bare mesh; distance is deterministic.
        priority = np.where(accepted > 0, 0, np.where(diagnostic > 0, 1, 2))
        order = np.lexsort((xx.ravel(), yy.ravel(), distance.ravel(), priority.ravel()))
        selected = next(int(value) for value in order if valid.ravel()[int(value)])
        row, column = np.unravel_index(selected, faces.shape)
        accepted_index = int(accepted[row, column])
        diagnostic_index = int(diagnostic[row, column])
        def region(index: int) -> str | None:
            return self.region_ids[index-1] if 1 <= index <= len(self.region_ids) else None
        face_id = int(faces[row, column])-1
        point_local = self._point_on_face(
            face_id,
            float(x0+column)+0.5,
            float(height-1-(y0+row))+0.5,
        )
        return NativePick(
            face_id=face_id,
            accepted_region_id=region(accepted_index),
            diagnostic_region_id=region(diagnostic_index),
            point_local=point_local,
        )

    def _point_on_face(
        self, face_id: int, x: float, y_top: float
    ) -> np.ndarray | None:
        if not 0 <= int(face_id) < len(self.mesh.faces):
            return None
        triangle = np.asarray(
            self.mesh.positions[self.mesh.faces[int(face_id)]], dtype=np.float64
        )
        camera = self._last_camera
        if camera is None:
            return triangle.mean(axis=0)
        try:
            ray = camera_rays_for_pixels(np.asarray([[x, y_top]]), camera)[0]
        except ValueError:
            return triangle.mean(axis=0)
        origin = camera.center_world-self.mesh.origin_world
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        denominator = float(np.dot(normal, ray))
        if abs(denominator) < 1e-12:
            return triangle.mean(axis=0)
        distance = float(np.dot(normal, triangle[0]-origin)/denominator)
        if distance <= 0:
            return triangle.mean(axis=0)
        point = origin+ray*distance
        # A raster edge can select a neighbouring sample in the 3x3 window.
        # If roundoff places the intersection outside this exact face, the
        # triangle centroid remains a valid, deterministic surface focus.
        return point if np.all(np.isfinite(point)) else triangle.mean(axis=0)

    def release(self) -> None:
        self._release_framebuffer()
        for index_buffer, face_id_buffer, vao in self._paint_resources.values():
            vao.release()
            face_id_buffer.release()
            index_buffer.release()
        self._paint_resources.clear()
        for resource in reversed(self._resources):
            resource.release()
        self._resources.clear()
