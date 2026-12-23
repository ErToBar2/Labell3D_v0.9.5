(() => {
  "use strict";

  const mesh = window.BR05_MESH;
  const benchmark = window.BR05_BENCHMARK;
  const viewSelections = window.BR05_ANALYSIS_VIEWS;
  const aggregation = window.BR05_AGGREGATION;
  const candidatePayload = window.BR05_CANDIDATES;
  const $ = (selector, root = document) => root.querySelector(selector);

  const missingPayloads = [
    [mesh, "mesh"],
    [benchmark, "2D benchmark"],
    [viewSelections, "expanded 2D evidence"],
    [aggregation, "3D aggregation"],
    [candidatePayload, "candidate filter"],
  ].filter(([value]) => !value).map(([, label]) => label);
  if (missingPayloads.length) {
    const message = `Missing local reviewer payload: ${missingPayloads.join(", ")}.`;
    const error = $("#scene-error");
    error.hidden = false;
    error.textContent = message;
    throw new Error(message);
  }
  const displayMeshFingerprint = mesh.displayMeshFingerprint;
  if (!displayMeshFingerprint
      || aggregation.displayMeshFingerprint !== displayMeshFingerprint
      || candidatePayload.displayMeshFingerprint !== displayMeshFingerprint) {
    const message = "The 3D analysis payloads do not match this delivery mesh. Rebuild the analysis payload before reviewing the 3D geometry.";
    const error = $("#scene-error");
    error.hidden = false;
    error.textContent = message;
    throw new Error(message);
  }

  const PALETTE = {
    recovered: [0.0, 0.62, 0.45, 1.0],
    missed: [0.84, 0.37, 0.0, 1.0],
    prediction: [0.337, 0.706, 0.914, 1.0],
    match: [0.36, 0.79, 0.53, 1.0],
  };
  const REFERENCE_IMAGE_PIXELS = 5280 * 3956;
  const annotationById = new Map(benchmark.annotations.map((item) => [item.id, item]));
  const predictionById = new Map(benchmark.predictions.map((item) => [item.id, item]));
  const imageById = new Map(benchmark.images.map((item) => [item.id, item]));
  const benchmarkRegionById = new Map(benchmark.groundTruthRegions.map((item) => [item.id, item]));
  const reviewRegionById = new Map(aggregation.groundTruth.map((item) => [item.id, item]));
  const referenceReview = aggregation.referenceReview || {
    referenceGtCount: aggregation.groundTruth.length,
    submittedGtCount: aggregation.groundTruth.length,
    referenceBySourceGtId: Object.fromEntries(aggregation.groundTruth.map((item) => [item.id, item.id])),
    referenceIds: aggregation.groundTruth.map((item) => item.id),
    supersededIds: [],
    warning: "",
  };
  const referenceGroundTruth = aggregation.groundTruth.filter((item) => item.referenceStatus !== "superseded");
  const supersededGroundTruth = aggregation.groundTruth.filter((item) => item.referenceStatus === "superseded");
  const referenceGtIds = new Set(referenceGroundTruth.map((item) => item.id));
  const referenceGtId = (gtId) => referenceReview.referenceBySourceGtId?.[gtId] || gtId;
  const displayIdBySourceGt = new Map(
    aggregation.groundTruth.map((item, index) => [item.id, /^GT-\d+$/.test(item.id) ? item.id : `GT-${String(index + 1).padStart(3, "0")}`]),
  );
  const displayGtId = (sourceGtId) => displayIdBySourceGt.get(sourceGtId) || sourceGtId;
  const candidateFields = candidatePayload.fields;
  const candidates = candidatePayload.records.map((values, index) => {
    const record = { index };
    candidateFields.forEach((field, fieldIndex) => { record[field] = values[fieldIndex]; });
    record.automaticMatch = Boolean(record.automaticMatch);
    return record;
  });
  const candidateIndexById = new Map(candidates.map((item) => [item.id, item.index]));
  const diagnosticOverlapIds = new Set(aggregation.candidateDetails.filter(item=>item.tp_area_m2>0).map(item=>item.id));
  const state = {
    regionIndex: 0,
    filteredCandidateIndices: candidates.map((item) => item.index),
    filterActive: false,
    filterLinkedGtIds: new Set(referenceGroundTruth.map((item) => item.id)),
  };

  function clamp(value, minimum, maximum) { return Math.min(maximum, Math.max(minimum, value)); }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function subtract(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function scale(a, amount) { return [a[0] * amount, a[1] * amount, a[2] * amount]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function length(a) { return Math.hypot(a[0], a[1], a[2]); }
  function normalise(a) {
    const magnitude = length(a);
    return magnitude > 1e-12 ? scale(a, 1 / magnitude) : [0, 0, 0];
  }
  function addScaled(a, b, amount) { return [a[0] + b[0] * amount, a[1] + b[1] * amount, a[2] + b[2] * amount]; }

  function perspective(fovY, aspect, near, far) {
    const f = 1 / Math.tan(fovY / 2);
    const output = new Float32Array(16);
    output[0] = f / aspect;
    output[5] = f;
    output[10] = (far + near) / (near - far);
    output[11] = -1;
    output[14] = (2 * far * near) / (near - far);
    return output;
  }

  function lookAt(eye, center, up) {
    const z = normalise(subtract(eye, center));
    let x = normalise(cross(up, z));
    if (length(x) < 1e-9) x = [1, 0, 0];
    const y = cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
    ]);
  }

  function multiply4(a, b) {
    const output = new Float32Array(16);
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        output[column * 4 + row] = a[row] * b[column * 4]
          + a[4 + row] * b[column * 4 + 1]
          + a[8 + row] * b[column * 4 + 2]
          + a[12 + row] * b[column * 4 + 3];
      }
    }
    return output;
  }

  function typedArray(base64, Type) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    if (bytes.byteLength % Type.BYTES_PER_ELEMENT) throw new Error("Invalid packed geometry byte length");
    return new Type(bytes.buffer);
  }

  function compileProgram(gl, vertexSource, fragmentSource) {
    function compile(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    }
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexSource));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  }

  class SceneViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false, stencil: true, powerPreference: "high-performance" });
      if (!this.gl) throw new Error("WebGL 2 is unavailable. The 2D evidence and histograms remain reviewable.");
      this.textured = mesh.base.renderMode === "texture-atlas";
      this.minimum = mesh.quantization.min;
      this.extent = mesh.quantization.extent;
      this.fullCenter = mesh.bounds.min.map((value, axis) => (value + mesh.bounds.max[axis]) * 0.5);
      this.fullRadius = length(mesh.bounds.max.map((value, axis) => (value - mesh.bounds.min[axis]) * 0.5));
      // Damage x/y comes from the authoritative source geometry. A per-vertex
      // reduced-mesh proxy supplies only depth, with a tiny tolerance to avoid
      // coplanar flicker without making hidden surfaces X-ray visible.
      this.overlaySurfacePull = 0.0005;
      this.activeOverlaySurfacePull = 0.0007;
      this.target = [...this.fullCenter];
      this.distance = this.fullRadius * 1.05 / Math.sin(Math.atan(Math.tan(Math.PI / 8) * Math.min(1, this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight))));
      this.yaw = -0.78;
      this.pitch = 0.34;
      this.selected = 0;
      this.layerVisibility = {
        showActiveGt: true,
        showActivePrediction: false,
        showAllGt: true,
        showFilteredPredictions: true,
      };
      // One overview opacity keeps the two optional context layers comparable.
      // Both layers remain disabled by default.
      this.overviewOpacity = 0.75;
      // Backwards-compatible bridge for the existing single prediction toggle.
      // New controls should call setLayerVisibility() with the explicit flags.
      Object.defineProperty(this, "showPredictions", {
        get: () => this.layerVisibility.showFilteredPredictions,
        set: (value) => { this.layerVisibility.showFilteredPredictions = Boolean(value); },
      });
      this.validPredictionById = new Map(aggregation.validPredictions.map((item) => [item.id, item]));
      this.associationsByGt = new Map();
      for (const association of aggregation.associations) {
        const targetIds = new Set([association.gtId, referenceGtId(association.gtId)]);
        for (const targetId of targetIds) {
          if (!this.associationsByGt.has(targetId)) this.associationsByGt.set(targetId, []);
          this.associationsByGt.get(targetId).push(association);
        }
      }
      for (const associations of this.associationsByGt.values()) {
        associations.sort((left, right) => (Number(right.iou) - Number(left.iou))
          || (Number(right.gtCoverage) - Number(left.gtCoverage))
          || (Number(right.sharedCells) - Number(left.sharedCells)));
      }
      this.drag = null;
      this.filteredSet = new Set();
      this.createPrograms();
      this.createGeometry();
      this.attachEvents();
      this.observer = new ResizeObserver(() => this.draw());
      this.observer.observe(canvas);
    }

    createPrograms() {
      const gl = this.gl;
      this.baseProgram = this.textured ? compileProgram(gl, `#version 300 es
        precision highp float;
        in vec3 a_position; in vec2 a_texcoord;
        uniform mat4 u_mvp; uniform vec3 u_qmin; uniform vec3 u_qextent;
        out vec2 v_texcoord;
        void main(){ vec3 p=u_qmin+a_position*u_qextent; gl_Position=u_mvp*vec4(p,1.0); v_texcoord=a_texcoord; }
      `, `#version 300 es
        precision highp float; in vec2 v_texcoord; uniform sampler2D u_texture; out vec4 out_color;
        void main(){ vec3 c=texture(u_texture,v_texcoord).rgb; out_color=vec4(mix(c,vec3(.46,.51,.52),.08),1.0); }
      `) : compileProgram(gl, `#version 300 es
        precision highp float;
        in vec3 a_position; in vec3 a_normal; in vec3 a_color;
        uniform mat4 u_mvp; uniform vec3 u_qmin; uniform vec3 u_qextent;
        out vec3 v_normal; out vec3 v_color;
        void main(){ vec3 p=u_qmin+a_position*u_qextent; gl_Position=u_mvp*vec4(p,1.0); v_normal=a_normal; v_color=a_color; }
      `, `#version 300 es
        precision highp float; in vec3 v_normal; in vec3 v_color; out vec4 out_color;
        void main(){ vec3 n=normalize(v_normal); vec3 l=normalize(vec3(.35,-.45,.82)); float s=.70+max(dot(n,l),0.0)*.34+max(dot(-n,l),0.0)*.08; out_color=vec4(v_color*min(s,1.06),1.0); }
      `);
      this.overlayProgram = compileProgram(gl, `#version 300 es
        precision highp float;
        in vec3 a_position; in vec3 a_depth_proxy;
        uniform mat4 u_mvp; uniform vec3 u_qmin; uniform vec3 u_qextent;
        uniform vec3 u_eye; uniform float u_surface_pull; uniform float u_source_quantized;
        void main(){
          vec3 decoded_position=u_qmin+a_position*u_qextent;
          vec3 p=mix(a_position,decoded_position,u_source_quantized);
          vec3 depth_position=p;
          vec3 to_eye=u_eye-depth_position;
          float eye_distance=length(to_eye);
          if(eye_distance>0.000001) depth_position+=to_eye/eye_distance*min(u_surface_pull,eye_distance*0.25);
          vec4 source_clip=u_mvp*vec4(p,1.0);
          vec4 depth_clip=u_mvp*vec4(depth_position,1.0);
          if(abs(depth_clip.w)>0.000001) source_clip.z=(depth_clip.z/depth_clip.w)*source_clip.w;
          gl_Position=source_clip;
        }
      `, `#version 300 es
        precision highp float; uniform vec4 u_color; out vec4 out_color;
        void main(){ out_color=u_color; }
      `);
      this.outlineProgram = compileProgram(gl, `#version 300 es
        precision highp float;
        in vec3 a_start; in vec3 a_end; in vec3 a_depth_start; in vec3 a_depth_end;
        in float a_t; in float a_side;
        uniform mat4 u_mvp; uniform vec2 u_viewport; uniform float u_half_width_px;
        uniform vec3 u_eye; uniform float u_surface_pull;
        void main(){
          vec3 start_depth=a_start;
          vec3 end_depth=a_end;
          vec3 start_to_eye=u_eye-start_depth;
          vec3 end_to_eye=u_eye-end_depth;
          float start_distance=length(start_to_eye);
          float end_distance=length(end_to_eye);
          if(start_distance>0.000001) start_depth+=start_to_eye/start_distance*min(u_surface_pull,start_distance*0.25);
          if(end_distance>0.000001) end_depth+=end_to_eye/end_distance*min(u_surface_pull,end_distance*0.25);
          vec4 start_clip=u_mvp*vec4(a_start,1.0);
          vec4 end_clip=u_mvp*vec4(a_end,1.0);
          vec4 start_depth_clip=u_mvp*vec4(start_depth,1.0);
          vec4 end_depth_clip=u_mvp*vec4(end_depth,1.0);
          if(start_clip.w<=0.0||end_clip.w<=0.0){ gl_Position=vec4(2.0,2.0,2.0,1.0); return; }
          vec2 delta=(end_clip.xy/end_clip.w-start_clip.xy/start_clip.w)*u_viewport;
          float magnitude=length(delta);
          if(magnitude<0.0001){ gl_Position=vec4(2.0,2.0,2.0,1.0); return; }
          vec2 perpendicular=vec2(-delta.y,delta.x)/magnitude;
          vec4 clip_position=mix(start_clip,end_clip,a_t);
          float depth_ndc=mix(start_depth_clip.z/start_depth_clip.w,end_depth_clip.z/end_depth_clip.w,a_t);
          clip_position.z=depth_ndc*clip_position.w;
          clip_position.xy+=perpendicular*a_side*(2.0*u_half_width_px/u_viewport)*clip_position.w;
          gl_Position=clip_position;
        }
      `, `#version 300 es
        precision highp float; uniform vec4 u_color; out vec4 out_color;
        void main(){ out_color=u_color; }
      `);
    }

    makeBuffer(data, target = this.gl.ARRAY_BUFFER, usage = this.gl.STATIC_DRAW) {
      const buffer = this.gl.createBuffer();
      this.gl.bindBuffer(target, buffer);
      this.gl.bufferData(target, data, usage);
      return buffer;
    }

    createGeometry(){
      const gl=this.gl,b=window.BR05_BINARY;
      this.basePositions=typedArray(mesh.base.positionsQ16,Uint16Array);
      this.base={positions:this.makeBuffer(this.basePositions),texcoords:this.makeBuffer(typedArray(mesh.base.texcoordsQ16,Uint16Array)),count:mesh.base.triangleCount*3,texture:this.createTexture(mesh.base.texture)};
      this.gtValues=b.gt;this.gt=this.makeBuffer(b.gt);this.gtDepth=this.makeBuffer(new Uint16Array(0));
      this.gtRibbon=this.makeBuffer(b.gtRibbons);this.gtRibbonCount=b.gtRibbons.length/14;
      this.observationBuffer=this.makeBuffer(b.observationPositions);this.observationIdBuffer=this.makeBuffer(b.observationIds);this.observationVertexCount=b.observationPositions.length/3;
      this.depthPositions=this.makeBuffer(b.depthPositions);this.depthIndices=this.makeBuffer(b.depthIndices,gl.ELEMENT_ARRAY_BUFFER);this.depthIndexCount=b.depthIndices.length;
      this.depthProgram=compileProgram(gl,`#version 300 es
        in vec3 a_position;uniform mat4 u_mvp;void main(){gl_Position=u_mvp*vec4(a_position,1.0);}`,
        `#version 300 es
        precision highp float;out vec4 c;void main(){c=vec4(0.0);}`);
      this.pickProgram=compileProgram(gl,`#version 300 es
        in vec3 a_position;uniform mat4 u_mvp;void main(){gl_Position=u_mvp*vec4(a_position,1.0);}`,
        `#version 300 es
        precision highp float;precision highp int;out vec4 c;void main(){uint z=uint(gl_FragCoord.z*16777215.0);c=vec4(float((z>>16u)&255u),float((z>>8u)&255u),float(z&255u),255.0)/255.0;}`);
      this.observationProgram=compileProgram(gl,`#version 300 es
        precision highp float;in vec3 a_position;in float a_observation;uniform mat4 u_mvp;uniform vec3 u_eye;flat out int v_observation;
        void main(){vec3 p=a_position;vec3 delta=u_eye-p;float d=length(delta);if(d>.000001)p+=delta/d*min(.0008,d*.25);gl_Position=u_mvp*vec4(p,1);v_observation=int(a_observation+.5);}`,
        `#version 300 es
        precision highp float;precision highp int;uniform sampler2D u_active;uniform vec4 u_color;flat in int v_observation;out vec4 c;
        void main(){if(texelFetch(u_active,ivec2(v_observation%256,v_observation/256),0).r<.5)discard;c=u_color;}`);
      this.activeTexture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,this.activeTexture);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
      this.activeTextureHeight=Math.ceil(aggregation.observations.length/256);this.activePixels=new Uint8Array(256*this.activeTextureHeight);this.activePixels.fill(255);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,256,this.activeTextureHeight,0,gl.RED,gl.UNSIGNED_BYTE,this.activePixels);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      this.inspectIndex=null;this.filteredSet=new Set(candidates.map(c=>c.index));this.filteredCandidateVertexCount=this.observationVertexCount;this.activePrecisePredictionRanges=[];this.rebuildActiveGeometry();
    }

    createTexture(source) {
      const gl = this.gl;
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([128, 136, 138]));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const image = new Image();
      image.addEventListener("load", () => {
        try {
          gl.bindTexture(gl.TEXTURE_2D, texture);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
          this.draw();
        } catch (error) {
          this.showError(`The preview texture could not be uploaded: ${error.message}`);
        } finally {
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        }
      });
      image.addEventListener("error", () => this.showError("The preview texture could not be loaded; geometry remains available."));
      image.src = typeof source === "string" ? source : (source.dataUri || source.path);
      return texture;
    }

    showError(message) {
      const error = $("#scene-error");
      error.hidden = false;
      error.textContent = message;
    }

    attachEvents() {
      this.canvas.addEventListener("pointerdown", (event) => {
        if((event.ctrlKey||event.metaKey)&&event.button===0){event.preventDefault();this.pickDamage(event.clientX,event.clientY);return;}
        if (![0, 1, 2].includes(event.button)) return;
        if (event.button === 1) event.preventDefault();
        this.canvas.setPointerCapture(event.pointerId);
        this.drag = { x: event.clientX, y: event.clientY, shift: event.shiftKey, button: event.button };
      });
      this.canvas.addEventListener("pointermove", (event) => {
        if (!this.drag) return;
        const dx = event.clientX - this.drag.x;
        const dy = event.clientY - this.drag.y;
        this.drag.x = event.clientX;
        this.drag.y = event.clientY;
        if (this.drag.shift || this.drag.button === 1 || this.drag.button === 2) this.pan(dx, dy);
        else {
          this.yaw -= dx * 0.006;
          this.pitch = clamp(this.pitch + dy * 0.006, -1.42, 1.42);
        }
        this.draw();
      });
      const endDrag = () => { this.drag = null; };
      this.canvas.addEventListener("pointerup", endDrag);
      this.canvas.addEventListener("pointercancel", endDrag);
      this.canvas.addEventListener("contextmenu", (event) => event.preventDefault());
      this.canvas.addEventListener("auxclick", (event) => { if (event.button === 1) event.preventDefault(); });
      this.canvas.addEventListener("wheel", (event) => {
        event.preventDefault();
        this.distance = clamp(this.distance * Math.exp(event.deltaY * 0.0012), 0.25, this.fullRadius * 9);
        this.draw();
      }, { passive: false });
      this.canvas.addEventListener("dblclick", (event) => {
        event.preventDefault();
        const hit = this.pickSurface(event.clientX, event.clientY);
        if (hit) this.setOrbitCenter(hit);
      });
    }

    eye() {
      const cp = Math.cos(this.pitch);
      return [
        this.target[0] + this.distance * cp * Math.cos(this.yaw),
        this.target[1] + this.distance * cp * Math.sin(this.yaw),
        this.target[2] + this.distance * Math.sin(this.pitch),
      ];
    }

    pan(dx, dy) {
      const eye = this.eye();
      const forward = normalise(subtract(this.target, eye));
      const right = normalise(cross(forward, [0, 0, 1]));
      const up = normalise(cross(right, forward));
      const amount = this.distance * 0.0016;
      this.target = addScaled(this.target, right, -dx * amount);
      this.target = addScaled(this.target, up, dy * amount);
    }

    fitAll() {
      this.target = [...this.fullCenter];
      this.distance = this.fullRadius * 1.05 / Math.sin(Math.atan(Math.tan(Math.PI / 8) * Math.min(1, this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight))));
      this.draw();
    }

    setLayerVisibility(flags = {}) {
      const supported = ["showActiveGt", "showActivePrediction", "showAllGt", "showFilteredPredictions"];
      for (const key of supported) {
        if (Object.prototype.hasOwnProperty.call(flags, key)) this.layerVisibility[key] = Boolean(flags[key]);
      }
      if(this.updateObservationMask)this.updateObservationMask();
      this.draw();
    }

    setOverviewOpacity(opacity) {
      const numericOpacity = Number(opacity);
      if (!Number.isFinite(numericOpacity)) return;
      this.overviewOpacity = clamp(numericOpacity, 0, 1);
      if(window.br05Reviewer?.redrawEvidence)window.br05Reviewer.redrawEvidence();
      this.draw();
    }

    setSelected(index, focus = false) {
      this.selected = index;
      this.rebuildActiveGeometry();
      if (focus) this.focusSelected();
      else this.draw();
    }

    focusSelected() {
      const region = aggregation.groundTruth[this.selected]; if(!region)return;
      const previousEye = this.eye();
      this.target = [...region.focus];
      this.distance = Math.max(1.5, region.focusRadius * 7.5, this.fullRadius * 0.016);
      const summedNormal = [0, 0, 0];
      const point = (vertex) => {
        const offset = vertex * 3;
        return [this.gtValues[offset], this.gtValues[offset + 1], this.gtValues[offset + 2]];
      };
      const end = region.surfaceStart + region.surfaceCount;
      for (let vertex = region.surfaceStart; vertex < end; vertex += 3) {
        const normal = cross(subtract(point(vertex + 1), point(vertex)), subtract(point(vertex + 2), point(vertex)));
        summedNormal[0] += normal[0];
        summedNormal[1] += normal[1];
        summedNormal[2] += normal[2];
      }
      let direction = region.viewDirection || normalise(summedNormal);
      const previousSide = subtract(previousEye, this.target);
      if (length(direction) < 1e-8) direction = normalise(previousSide);
      if (!region.viewDirection && dot(direction, previousSide) < 0) direction = scale(direction, -1);
      this.yaw = Math.atan2(direction[1], direction[0]);
      this.pitch = clamp(Math.asin(clamp(direction[2], -1, 1)), -1.42, 1.42);
      this.draw();
    }

    setCandidateFilter(indices,redraw=true){this.filteredSet=new Set(indices);if(this.activeTexture)this.updateObservationMask();if(redraw)this.draw();}

    surfacePoint(values, vertex, quantized = false) {
      const offset = vertex * 3;
      if (!quantized) return [values[offset], values[offset + 1], values[offset + 2]];
      return [0, 1, 2].map((axis) => this.minimum[axis] + values[offset + axis] / 65535 * this.extent[axis]);
    }

    boundaryRibbonData(values, depthValues, ranges, quantized = false) {
      const output = [];
      const ribbonCorners = [[0, -1], [0, 1], [1, -1], [1, -1], [0, 1], [1, 1]];
      const pointKey = (vertex) => {
        const offset = vertex * 3;
        return `${values[offset]},${values[offset + 1]},${values[offset + 2]}`;
      };

      for (const range of ranges) {
        const edges = new Map();
        const triangles = new Set();
        const end = range.surfaceStart + range.surfaceCount;
        for (let vertex = range.surfaceStart; vertex < end; vertex += 3) {
          const vertices = [vertex, vertex + 1, vertex + 2];
          const keys = vertices.map(pointKey);
          if (new Set(keys).size < 3) continue;
          const triangleKey = [...keys].sort().join(";");
          if (triangles.has(triangleKey)) continue;
          triangles.add(triangleKey);
          for (let edgeIndex = 0; edgeIndex < 3; edgeIndex += 1) {
            const startIndex = vertices[edgeIndex];
            const endIndex = vertices[(edgeIndex + 1) % 3];
            const startKey = keys[edgeIndex];
            const endKey = keys[(edgeIndex + 1) % 3];
            const edgeKey = startKey < endKey ? `${startKey}|${endKey}` : `${endKey}|${startKey}`;
            const edge = edges.get(edgeKey);
            if (edge) edge.count += 1;
            else edges.set(edgeKey, { count: 1, startIndex, endIndex });
          }
        }

        for (const edge of edges.values()) {
          // Incidence one is a real surface boundary. Higher odd incidences are
          // non-manifold joins in a few reviewed surfaces, not display outlines.
          if (edge.count !== 1) continue;
          const start = this.surfacePoint(values, edge.startIndex, quantized);
          const endPoint = this.surfacePoint(values, edge.endIndex, quantized);
          const depthStart = this.surfacePoint(depthValues, edge.startIndex, true);
          const depthEnd = this.surfacePoint(depthValues, edge.endIndex, true);
          for (const [t, side] of ribbonCorners) {
            output.push(
              start[0], start[1], start[2],
              endPoint[0], endPoint[1], endPoint[2],
              depthStart[0], depthStart[1], depthStart[2],
              depthEnd[0], depthEnd[1], depthEnd[2],
              t, side,
            );
          }
        }
      }
      return new Float32Array(output);
    }

    segmentRibbonData(values, depthValues, ranges, quantized = false) {
      const output = [];
      const ribbonCorners = [[0, -1], [0, 1], [1, -1], [1, -1], [0, 1], [1, 1]];
      for (const range of ranges) {
        const end = range.boundaryStart + range.boundaryCount;
        if (range.boundaryCount % 2) throw new Error("Malformed precise prediction boundary range");
        for (let vertex = range.boundaryStart; vertex < end; vertex += 2) {
          const start = this.surfacePoint(values, vertex, quantized);
          const endPoint = this.surfacePoint(values, vertex + 1, quantized);
          const depthStart = this.surfacePoint(depthValues, vertex, true);
          const depthEnd = this.surfacePoint(depthValues, vertex + 1, true);
          for (const [t, side] of ribbonCorners) {
            output.push(
              start[0], start[1], start[2],
              endPoint[0], endPoint[1], endPoint[2],
              depthStart[0], depthStart[1], depthStart[2],
              depthEnd[0], depthEnd[1], depthEnd[2],
              t, side,
            );
          }
        }
      }
      return new Float32Array(output);
    }

    uploadDynamicBuffer(buffer, values) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, values, gl.DYNAMIC_DRAW);
    }

    rebuildActiveGeometry(){const row=aggregation.groundTruth[this.selected];const ids=this.inspectIndex===null?(row?.analysisPredictionIds||[]):[candidates[this.inspectIndex].id];this.activePrecisePredictionRanges=ids.map(id=>({id}));this.activePredictionInfo={kind:'saved-prediction-surface',ids};if(this.activeTexture)this.updateObservationMask();}

    resize() {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(this.canvas.clientWidth * ratio));
      const height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
      if (this.canvas.width !== width || this.canvas.height !== height) {
        this.canvas.width = width;
        this.canvas.height = height;
      }
      this.gl.viewport(0, 0, width, height);
      return width / height;
    }

    matrix() {
      const aspect = this.resize();
      return multiply4(
        perspective(Math.PI / 4, aspect, Math.max(0.01, this.distance / 5000), Math.max(this.fullRadius * 8, this.distance + this.fullRadius * 4)),
        lookAt(this.eye(), this.target, [0, 0, 1]),
      );
    }

    bindPosition(program, buffer) {
      const location = this.gl.getAttribLocation(program, "a_position");
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, buffer);
      this.gl.enableVertexAttribArray(location);
      this.gl.vertexAttribPointer(location, 3, this.gl.UNSIGNED_SHORT, true, 0, 0);
    }

    bindOverlayGeometry(positionBuffer,depthBuffer,sourceQuantized=false) {
      const gl=this.gl;let loc=gl.getAttribLocation(this.overlayProgram,'a_position');gl.bindBuffer(gl.ARRAY_BUFFER,positionBuffer);
      gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,sourceQuantized?gl.UNSIGNED_SHORT:gl.FLOAT,sourceQuantized,0,0);
      loc=gl.getAttribLocation(this.overlayProgram,'a_depth_proxy');if(loc>=0){gl.bindBuffer(gl.ARRAY_BUFFER,depthBuffer);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.UNSIGNED_SHORT,true,0,0);}
      gl.uniform1f(gl.getUniformLocation(this.overlayProgram,'u_source_quantized'),sourceQuantized?1:0);
    }

    setMatrix(program, matrix) {
      const gl = this.gl;
      gl.uniformMatrix4fv(gl.getUniformLocation(program, "u_mvp"), false, matrix);
      gl.uniform3fv(gl.getUniformLocation(program, "u_qmin"), this.minimum);
      gl.uniform3fv(gl.getUniformLocation(program, "u_qextent"), this.extent);
    }

    overlaySettings(color, surfacePull = this.overlaySurfacePull) {
      const gl = this.gl;
      gl.uniform4fv(gl.getUniformLocation(this.overlayProgram, "u_color"), color);
      gl.uniform3fv(gl.getUniformLocation(this.overlayProgram, "u_eye"), this.eye());
      gl.uniform1f(gl.getUniformLocation(this.overlayProgram, "u_surface_pull"), surfacePull);
    }

    drawRange(buffer, depthBuffer, item, color, surfacePull = this.overlaySurfacePull, sourceQuantized = false) {
      this.bindOverlayGeometry(buffer, depthBuffer, sourceQuantized);
      this.overlaySettings(color, surfacePull);
      this.gl.drawArrays(this.gl.TRIANGLES, item.surfaceStart, item.surfaceCount);
    }

    drawActiveRange(buffer, depthBuffer, item, color, alpha = 0.24, sourceQuantized = false) {
      this.drawRange(
        buffer,
        depthBuffer,
        item,
        [color[0], color[1], color[2], alpha],
        this.activeOverlaySurfacePull,
        sourceQuantized,
      );
    }

    drawOutline(buffer,count,color,width,matrix,surfacePull=this.activeOverlaySurfacePull) {
      if(!count)return;const gl=this.gl,p=this.outlineProgram;gl.useProgram(p);gl.uniformMatrix4fv(gl.getUniformLocation(p,'u_mvp'),false,matrix);
      gl.uniform2f(gl.getUniformLocation(p,'u_viewport'),this.canvas.width,this.canvas.height);gl.uniform3fv(gl.getUniformLocation(p,'u_eye'),this.eye());
      gl.uniform1f(gl.getUniformLocation(p,'u_surface_pull'),surfacePull);gl.uniform1f(gl.getUniformLocation(p,'u_half_width_px'),width*this.canvas.width/this.canvas.clientWidth/2);
      gl.uniform4fv(gl.getUniformLocation(p,'u_color'),color);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
      for(const [name,size,offset] of [['a_start',3,0],['a_end',3,3],['a_depth_start',3,6],['a_depth_end',3,9],['a_t',1,12],['a_side',1,13]]){
        const loc=gl.getAttribLocation(p,name);if(loc<0)continue;gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,56,offset*4);}
      gl.drawArrays(gl.TRIANGLES,0,count);
    }

    updateObservationMask(){
      const result=window.BR05_FILTER_RESULT,gl=this.gl,scope=document.querySelector('#agreement-scope')?.value;
      const agreement=document.querySelector('#surface-agreement')?.checked&&this.inspectIndex===null;
      let related=null;if(this.inspectIndex!==null)related=new Set([this.inspectIndex]);
      else if((agreement&&scope==='selected'&&!this.layerVisibility.showFilteredPredictions)||(!agreement&&!this.layerVisibility.showFilteredPredictions))related=new Set((aggregation.groundTruth[this.selected]?.analysisPredictionIds||[]).map(id=>Number(id.split('-')[1])-1));
      this.activePixels.fill(0);let count=0;
      for(let i=0;i<aggregation.observations.length;i++){const group=aggregation.observations[i].group;const visible=(!result||result.observations[i])&&(!related||related.has(group))&&this.filteredSet.has(group)&&(agreement||this.inspectIndex!==null||this.layerVisibility.showFilteredPredictions);if(visible){this.activePixels[i]=255;count++}}
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.activeTexture);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,256,this.activeTextureHeight,gl.RED,gl.UNSIGNED_BYTE,this.activePixels);this.visibleObservations=count;
    }
    drawObservations(matrix,color,start=0,count=this.observationVertexCount){const gl=this.gl,p=this.observationProgram;gl.useProgram(p);gl.uniformMatrix4fv(gl.getUniformLocation(p,'u_mvp'),false,matrix);gl.uniform3fv(gl.getUniformLocation(p,'u_eye'),this.eye());gl.uniform4fv(gl.getUniformLocation(p,'u_color'),color);
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.activeTexture);gl.uniform1i(gl.getUniformLocation(p,'u_active'),1);
      let loc=gl.getAttribLocation(p,'a_position');gl.bindBuffer(gl.ARRAY_BUFFER,this.observationBuffer);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.FLOAT,false,0,0);
      loc=gl.getAttribLocation(p,'a_observation');gl.bindBuffer(gl.ARRAY_BUFFER,this.observationIdBuffer);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,1,gl.UNSIGNED_INT,false,0,0);gl.drawArrays(gl.TRIANGLES,start,count);
    }
    draw(){
      if(!this.base||!this.canvas.clientWidth||!this.canvas.clientHeight)return;
      const gl=this.gl,m=this.matrix();gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.colorMask(true,true,true,true);gl.stencilMask(255);gl.clearStencil(0);gl.clearColor(.024,.075,.102,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT|gl.STENCIL_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.depthMask(true);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);gl.disable(gl.STENCIL_TEST);
      gl.useProgram(this.baseProgram);this.setMatrix(this.baseProgram,m);this.bindPosition(this.baseProgram,this.base.positions);
      const uv=gl.getAttribLocation(this.baseProgram,'a_texcoord');gl.bindBuffer(gl.ARRAY_BUFFER,this.base.texcoords);gl.enableVertexAttribArray(uv);gl.vertexAttribPointer(uv,2,gl.UNSIGNED_SHORT,true,0,0);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.base.texture);gl.uniform1i(gl.getUniformLocation(this.baseProgram,'u_texture'),0);gl.drawArrays(gl.TRIANGLES,0,this.base.count);
      gl.clear(gl.DEPTH_BUFFER_BIT);gl.colorMask(false,false,false,false);this.drawSourceDepth(this.depthProgram,m);gl.colorMask(true,true,true,true);
      gl.depthFunc(gl.LEQUAL);gl.depthMask(false);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(-1,-1);
      const agreement=document.querySelector('#surface-agreement')?.checked&&this.inspectIndex===null,scope=document.querySelector('#agreement-scope')?.value;
      const gtRows=agreement?(scope==='selected'?[aggregation.groundTruth[this.selected]]:aggregation.groundTruth):this.layerVisibility.showAllGt?aggregation.groundTruth:this.layerVisibility.showActiveGt?[aggregation.groundTruth[this.selected]]:[];
      this.updateObservationMask();
      const opacity=this.overviewOpacity;
      const drawGt=(color)=>{gl.useProgram(this.overlayProgram);this.setMatrix(this.overlayProgram,m);for(const row of gtRows.filter(Boolean))this.drawRange(this.gt,this.gtDepth,row,color,.0008,false);};
      // Occupancy is independent of colour toggles: bit 1 = GT, bit 2 = P.
      gl.enable(gl.STENCIL_TEST);gl.colorMask(false,false,false,false);
      gl.stencilMask(1);gl.stencilFunc(gl.ALWAYS,1,1);gl.stencilOp(gl.KEEP,gl.KEEP,gl.REPLACE);drawGt([0,0,0,0]);
      gl.stencilMask(2);gl.stencilFunc(gl.ALWAYS,2,2);this.drawObservations(m,[0,0,0,0]);
      gl.colorMask(true,true,true,true);
      // Bit 4 records painted fragments, avoiding stacked alpha from views.
      gl.stencilMask(4);gl.stencilOp(gl.KEEP,gl.KEEP,gl.INVERT);
      if(agreement){
        if($('#agreement-fn').checked){gl.stencilFunc(gl.EQUAL,1,7);drawGt([.835,.369,0,.88*opacity]);}
        const tp=$('#agreement-tp').checked;
        if(tp){gl.stencilFunc(gl.EQUAL,3,7);drawGt([0,.62,.451,.96*opacity]);}
        if($('#agreement-prediction').checked||$('#agreement-fp').checked){
          gl.stencilFunc(gl.EQUAL,2,($('#agreement-prediction').checked&&!tp)?6:7);
          this.drawObservations(m,[0,.447,.698,.94*opacity]);
        }
      }else{
        gl.stencilMask(0);gl.stencilFunc(gl.EQUAL,1,1);drawGt([.941,.894,.259,.24*opacity]);
        gl.stencilMask(4);gl.stencilFunc(gl.EQUAL,2,6);this.drawObservations(m,[0,.447,.698,.72*opacity]);
      }
      gl.disable(gl.STENCIL_TEST);gl.disable(gl.POLYGON_OFFSET_FILL);gl.depthMask(false);
      // The yellow instance outline is independent of filters and agreement.
      // It is rendered last and above every fill, including the context mesh.
      gl.disable(gl.DEPTH_TEST);
      for(const row of gtRows.filter(Boolean)){const width=row===aggregation.groundTruth[this.selected]?2.7:1.5;this.drawGtOutlineRange(row,width+1.6,m,[0,0,0,.76]);}
      for(const row of gtRows.filter(Boolean)){const width=row===aggregation.groundTruth[this.selected]?2.7:1.5;this.drawGtOutlineRange(row,width,m);}
      gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.stencilMask(255);
    }
    drawGtOutlineRange(row,width,matrix,color=[.941,.894,.259,1]){
      if(!row.outlineCount)return;const gl=this.gl,p=this.outlineProgram;gl.useProgram(p);gl.uniformMatrix4fv(gl.getUniformLocation(p,'u_mvp'),false,matrix);gl.uniform2f(gl.getUniformLocation(p,'u_viewport'),this.canvas.width,this.canvas.height);gl.uniform3fv(gl.getUniformLocation(p,'u_eye'),this.eye());gl.uniform1f(gl.getUniformLocation(p,'u_surface_pull'),0);gl.uniform1f(gl.getUniformLocation(p,'u_half_width_px'),width*this.canvas.width/this.canvas.clientWidth/2);gl.uniform4fv(gl.getUniformLocation(p,'u_color'),color);
      gl.bindBuffer(gl.ARRAY_BUFFER,this.gtRibbon);for(const [name,size,offset]of[['a_start',3,0],['a_end',3,3],['a_depth_start',3,6],['a_depth_end',3,9],['a_t',1,12],['a_side',1,13]]){const loc=gl.getAttribLocation(p,name);if(loc<0)continue;gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,56,offset*4)}gl.drawArrays(gl.TRIANGLES,row.outlineStart,row.outlineCount);
    }
    drawSourceDepth(program,matrix){const gl=this.gl;gl.useProgram(program);gl.uniformMatrix4fv(gl.getUniformLocation(program,'u_mvp'),false,matrix);const loc=gl.getAttribLocation(program,'a_position');gl.bindBuffer(gl.ARRAY_BUFFER,this.depthPositions);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,this.depthIndices);gl.drawElements(gl.TRIANGLES,this.depthIndexCount,gl.UNSIGNED_INT,0);}
    pickSurface(clientX,clientY){
      const gl=this.gl,m=this.matrix(),rect=this.canvas.getBoundingClientRect(),w=this.canvas.width,h=this.canvas.height,x=Math.floor((clientX-rect.left)*w/rect.width),y=h-1-Math.floor((clientY-rect.top)*h/rect.height);if(x<0||y<0||x>=w||y>=h)return null;
      const color=gl.createTexture(),depth=gl.createRenderbuffer(),fbo=gl.createFramebuffer();gl.bindTexture(gl.TEXTURE_2D,color);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.bindRenderbuffer(gl.RENDERBUFFER,depth);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,color,0);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);gl.colorMask(true,true,true,true);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);gl.disable(gl.STENCIL_TEST);gl.depthFunc(gl.LESS);gl.disable(gl.BLEND);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);this.drawSourceDepth(this.pickProgram,m);const rgba=new Uint8Array(4);gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgba);gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.deleteFramebuffer(fbo);gl.deleteRenderbuffer(depth);gl.deleteTexture(color);this.draw();if(!rgba[3])return null;const z=((rgba[0]<<16)|(rgba[1]<<8)|rgba[2])/16777215;const p=new DOMPoint((x+.5)/w*2-1,(y+.5)/h*2-1,z*2-1,1).matrixTransform(new DOMMatrix(Array.from(m)).inverse());return[p.x/p.w,p.y/p.w,p.z/p.w];
    }
    pickDamage(clientX,clientY){
      const gl=this.gl,m=this.matrix(),rect=this.canvas.getBoundingClientRect(),w=this.canvas.width,h=this.canvas.height;
      const x=Math.floor((clientX-rect.left)*w/rect.width),y=h-1-Math.floor((clientY-rect.top)*h/rect.height);if(x<0||y<0||x>=w||y>=h)return;
      const texture=gl.createTexture(),depth=gl.createRenderbuffer(),fbo=gl.createFramebuffer();
      gl.bindTexture(gl.TEXTURE_2D,texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      gl.bindRenderbuffer(gl.RENDERBUFFER,depth);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,texture,0);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);
      gl.colorMask(true,true,true,true);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.disable(gl.BLEND);gl.disable(gl.STENCIL_TEST);gl.disable(gl.DITHER);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      gl.colorMask(false,false,false,false);this.drawSourceDepth(this.depthProgram,m);gl.colorMask(true,true,true,true);gl.depthFunc(gl.LEQUAL);gl.depthMask(false);gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(-1,-1);this.updateObservationMask();
      const color=id=>[(id&255)/255,((id>>8)&255)/255,((id>>16)&255)/255,1];
      for(let i=0;i<aggregation.observations.length;){const first=aggregation.observations[i],g=first.group;let j=i+1;while(j<aggregation.observations.length&&aggregation.observations[j].group===g)j++;const last=aggregation.observations[j-1];if(this.filteredSet.has(g))this.drawObservations(m,color(g+aggregation.groundTruth.length+1),first.surfaceStart,last.surfaceStart+last.surfaceCount-first.surfaceStart);i=j;}
      const agreement=$('#surface-agreement').checked&&this.inspectIndex===null,rows=agreement?($('#agreement-scope').value==='selected'?[aggregation.groundTruth[this.selected]]:aggregation.groundTruth):this.layerVisibility.showAllGt?aggregation.groundTruth:this.layerVisibility.showActiveGt?[aggregation.groundTruth[this.selected]]:[];
      gl.useProgram(this.overlayProgram);this.setMatrix(this.overlayProgram,m);for(const row of rows.filter(Boolean))this.drawRange(this.gt,this.gtDepth,row,color(aggregation.groundTruth.indexOf(row)+1),.0008,false);
      const pixel=new Uint8Array(4);gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);const id=pixel[0]+256*pixel[1]+65536*pixel[2];
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.deleteFramebuffer(fbo);gl.deleteRenderbuffer(depth);gl.deleteTexture(texture);gl.enable(gl.DITHER);gl.disable(gl.POLYGON_OFFSET_FILL);this.draw();
      if(id>0&&id<=aggregation.groundTruth.length)selectRegion(id-1,false);else if(id>aggregation.groundTruth.length)activatePrediction(id-aggregation.groundTruth.length-1);
    }
    setOrbitCenter(point){const old=this.eye(),v=subtract(old,point);this.target=[...point];this.distance=Math.max(.05,length(v));this.yaw=Math.atan2(v[1],v[0]);this.pitch=clamp(Math.asin(v[2]/this.distance),-1.42,1.42);this.draw();}

  }

  function ringArea(points) {
    if (!points || points.length < 3) return 0;
    let twiceArea = 0;
    for (let index = 0; index < points.length; index += 1) {
      const next = points[(index + 1) % points.length];
      twiceArea += points[index][0] * next[1] - next[0] * points[index][1];
    }
    return Math.abs(twiceArea) * 0.5;
  }

  function formatInteger(value) { return Math.round(value).toLocaleString("en-US"); }

  const annotationsByImage = new Map();
  const originalAnnotationsByImage = new Map();
  const projectedAnnotationsByImage = new Map();
  const predictionsByImage = new Map();
  for (const annotation of benchmark.annotations) {
    if (!annotationsByImage.has(annotation.imageId)) annotationsByImage.set(annotation.imageId, []);
    annotationsByImage.get(annotation.imageId).push(annotation);
    const roleMap = annotation.role === "original" ? originalAnnotationsByImage : projectedAnnotationsByImage;
    if (!roleMap.has(annotation.imageId)) roleMap.set(annotation.imageId, []);
    roleMap.get(annotation.imageId).push(annotation);
  }
  for (const prediction of benchmark.predictions) {
    if (!predictionsByImage.has(prediction.imageId)) predictionsByImage.set(prediction.imageId, []);
    predictionsByImage.get(prediction.imageId).push(prediction);
  }

  function cardPolygons(card) {
    if (Array.isArray(card.polygons)) return card.polygons;
    if (!Array.isArray(card.contours)) return [];
    return card.contours.map((contour) => [contour.exterior, ...(contour.holes || [])]);
  }

  function formatPercent(value) {
    if (!Number.isFinite(Number(value))) return "visibility ranked";
    return `${Math.round(Number(value) * 100)}% visible`;
  }

  function formatMetricPercent(value) {
    return Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(2)}%` : "—";
  }

  function renderPaperMetrics() {
    const m=aggregation.currentMetrics;
    $('#paper-2d-metrics').textContent=`IoU ${formatMetricPercent(m.iou)} · Dice ${formatMetricPercent(m.dice)}`;
    $('#paper-3d-metrics').textContent=`Found ${formatMetricPercent(m.recall)} · ${m.tp_area_m2.toFixed(3)} / ${m.gt_area_m2.toFixed(3)} m²`;
  }

  function evidenceSlot(card,row,ordinal,gtId) {
    const selected=(card.annotationIds||[]).map(id=>annotationById.get(id)).filter(Boolean);
    const image=imageById.get(card.imageId);if(!image)throw new Error('Missing current image '+card.imageId);
    const maskComparison=Boolean(card.gtMaskUrl||card.predictionMaskDataUri);
    const slot={...card,gtId,row,ordinal,image,selectedAnnotations:selected,annotation:selected[0]||null,prediction:null,
      coveragePolygons:[],aggregateGtPolygons:[],aggregatePartPolygons:[],imageAnnotations:selected,
      imageOriginalAnnotations:originalAnnotationsByImage.get(image.id)||[],imageProjectedAnnotations:[],imagePredictions:[],maskComparison};
    const labels={annotation:'Original full-frame annotations',surface_reprojection:'GT surface reprojected into image',
      current_predictions_frame:'Segmentation predictions',current_aggregate:'Aggregated 3D prediction and GT',full_frame:'Full-frame prediction and available labels'};
    slot.kindClass=row==='annotation'?'original':row==='projection'?'projection':'aggregate';
    slot.label=labels[card.kind]||labels[row]||'Current evidence';slot.tag=row==='annotation'?'Original':row==='projection'?'Projection':'Current run';
    slot.subtitle=image.id;slot.footLeft=`${image.width} × ${image.height} native pixels`;
    slot.footRight=row==='annotation'?`${selected.length} source polygon${selected.length===1?'':'s'}`:(card.kind==='current_predictions_frame'||row==='frame'?'Native regions · live 2D size/mean gates':'Saved 3D surface · all live gates');
    slot.tooltip=slot.label+' — '+image.id;return slot;
  }

  class EvidenceCard {
    constructor(slot) {
      this.slot = slot;
      this.zoom = { scale: 1, x: 0, y: 0 };
      this.visibility = {
        annotations: true,
        prediction: Boolean(slot.prediction),
        allPredictions: false,
        allAnnotations: false,
        allProjections: false,
        aggregateGt: true,
        aggregatePrediction: Boolean(slot.predictionMaskDataUri),
        aggregateParts: false,
      };
      this.element = document.createElement("article");
      this.element.className = `image-card ${slot.kindClass}`;
      this.element.title = slot.tooltip;
      this.render();
    }

    render() {
      const heading = document.createElement("div");
      heading.className = "image-card-head";
      const title = document.createElement("div");
      title.className = "image-card-title";
      const strong = document.createElement("strong");
      strong.textContent = this.slot.label;
      strong.title = this.slot.label;
      const subtitle = document.createElement("span");
      subtitle.textContent = this.slot.subtitle;
      subtitle.title = this.slot.subtitle;
      title.title = this.slot.tooltip;
      title.append(strong, subtitle);
      const tag = document.createElement("span");
      tag.className = "evidence-tag";
      tag.textContent = this.slot.tag;
      tag.title = this.slot.tooltip;
      const expand = document.createElement("button");
      expand.type = "button";
      expand.className = "expand-view";
      expand.textContent = "Enlarge";
      expand.setAttribute("aria-label", `Enlarge ${this.slot.label}`);
      expand.addEventListener("click", () => {
        const expanded = this.element.classList.toggle("expanded");
        expand.textContent = expanded ? "Reduce" : "Enlarge";
        this.resetZoom();
        if (expanded) this.element.scrollIntoView({ block: "nearest", behavior: "smooth" });
      });
      const nativeButton=document.createElement('button');nativeButton.type='button';nativeButton.className='expand-view';nativeButton.textContent='1:1';nativeButton.title='One image pixel per display pixel';
      nativeButton.onclick=()=>{const rect=this.stage.getBoundingClientRect();this.zoomAt(rect.left+rect.width/2,rect.top+rect.height/2,Math.max(1,this.slot.image.width/(rect.width*(window.devicePixelRatio||1))));};
      const originalLink=document.createElement('a');originalLink.href=this.slot.image.file;originalLink.target='_blank';originalLink.rel='noopener';originalLink.textContent='Full image';originalLink.className='native-image-link';
      heading.append(title,tag,nativeButton,expand,originalLink);
      this.element.append(heading);

      this.stage = document.createElement("div");
      this.stage.className = "image-stage";
      this.stage.style.aspectRatio=`${this.slot.image.width} / ${this.slot.image.height}`;
      this.stage.tabIndex = 0;
      this.stage.setAttribute("role", "img");
      this.stage.setAttribute("aria-label", `${this.slot.label} for ${this.slot.gtId}; click to zoom and drag to pan`);
      this.layer = document.createElement("div");
      this.layer.className = "image-layer";
      this.image = document.createElement("img");
      this.image.alt = `${this.slot.label} for the selected ground-truth region`;
      this.image.loading = "lazy";
      this.image.decoding = "async";
      this.canvas = document.createElement("canvas");
      this.image.addEventListener("load", () => {
        this.stage.style.aspectRatio = `${this.image.naturalWidth} / ${this.image.naturalHeight}`;
        this.canvas.width = this.image.naturalWidth;
        this.canvas.height = this.image.naturalHeight;
        this.drawOverlay();
      });
      this.image.addEventListener('error',()=>{this.stage.dataset.imageError='true';this.stage.title='Full-resolution source image could not be loaded';});
      this.image.src = this.slot.image.file;
      this.layer.append(this.image);
      this.aggregateMask = null;
      if (false /* v3 draws HQ native vectors */) {
        this.aggregateMask = document.createElement("img");
        this.aggregateMask.className = "aggregate-prediction-mask";
        this.aggregateMask.alt = "";
        this.aggregateMask.setAttribute("aria-hidden", "true");
        this.aggregateMask.decoding = "async";
        this.aggregateMask.loading = "lazy";
        this.aggregateMask.src = this.slot.predictionMaskDataUri;
        this.layer.append(this.aggregateMask);
      }
      this.gtMask=null;
      if(this.slot.gtMaskUrl){this.gtMask=document.createElement('img');this.gtMask.className='aggregate-prediction-mask aggregate-groundtruth-mask';this.gtMask.alt='';this.gtMask.loading='lazy';this.gtMask.decoding='async';/* v3 loads native vector surface paths */this.layer.append(this.gtMask);}
      this.surfaceMode='';this.agreementMask=null;
      if(this.slot.kind==='current_aggregate'){this.agreementMask=document.createElement('img');this.agreementMask.className='aggregate-prediction-mask';this.agreementMask.alt='';this.agreementMask.style.display='none';this.layer.append(this.agreementMask);}
      this.layer.append(this.canvas);
      this.stage.append(this.layer);
      this.attachImageNavigation();
      this.element.append(this.stage);

      const foot = document.createElement("div");
      foot.className = "image-card-foot";
      const left = document.createElement("span");
      const right = document.createElement("span");
      left.textContent = this.slot.footLeft;
      right.textContent = this.slot.footRight;
      left.title = this.slot.footLeftTitle || this.slot.footLeft;
      right.title = this.slot.footRightTitle || this.slot.footRight;
      foot.append(left, right);
      this.element.append(foot);

      const controls = document.createElement("div");
      controls.className = "overlay-controls";
      if (this.isAggregateCard()) {
        const partsControl = $("#aggregate-parts-control-template")?.content.firstElementChild.cloneNode(true);
        const partsInput = partsControl ? $("[data-aggregate-parts-toggle]", partsControl) : null;
        if (partsInput) {
          partsInput.disabled = !this.slot.aggregatePartPolygons.length;
          partsInput.addEventListener("change", () => {
            this.visibility.aggregateParts = partsInput.checked;
            this.drawOverlay();
          });
          partsControl.classList.toggle("disabled", partsInput.disabled);
          partsControl.title = partsInput.disabled
            ? "No contributing source part is available in this displayed reference image."
            : `Show or hide ${this.slot.aggregatePartPolygons.length} contributing source ${this.slot.aggregatePartPolygons.length === 1 ? "part" : "parts"} visible in this displayed reference image.`;
        }
        controls.append(
          this.makeToggle(
            this.slot.row === "frame" ? "Available original labels" : "Projected GT",
            "aggregateGt",
            true,
            !this.slot.aggregateGtPolygons.length && !this.slot.gtMaskUrl,
            "Show or hide the aggregated ground-truth union in this representative image.",
          ),
          this.makeToggle(
            this.slot.kind === "current_aggregate" ? "Aggregated prediction" : "Full-frame prediction",
            "aggregatePrediction",
            true,
            !this.slot.predictionMaskDataUri,
            "Show or hide the representative-camera-visible part of the aggregated 3D candidate.",
          ),
        );
        if (partsControl && this.slot.aggregatePartPolygons.length) controls.append(partsControl);
      } else if (this.isLabelCard()) {
        const originalCount = this.slot.imageOriginalAnnotations.length;
        const projectionCount = this.slot.imageProjectedAnnotations.length;
        controls.append(
          this.makeToggle(
            this.slot.row === "projection"
              ? "Projection"
              : this.slot.selectedAnnotations.length > 1 ? "Annotations" : "Annotation",
            "annotations",
            true,
            !this.slot.annotation && !this.slot.coveragePolygons.length,
            `Show or hide this selected ${this.slot.role === "original" ? "annotation" : "possible label projection"}.`,
          ),
          this.makeToggle(
            "All annotations",
            "allAnnotations",
            false,
            !originalCount,
            originalCount ? `Show all ${originalCount} original ${originalCount === 1 ? "annotation" : "annotations"} in this image.` : "No original annotations are present in this image.",
          ),
          this.makeToggle(
            "All label projections",
            "allProjections",
            false,
            !projectionCount,
            projectionCount ? `Show all ${projectionCount} label ${projectionCount === 1 ? "projection" : "projections"} in this image.` : "No label projections are present in this image.",
          ),
        );
      } else {
        const referenceComparison = ["reference_image_diagnostic", "superseded_audit"]
          .includes(this.slot.evaluationRole);
        controls.append(
          this.makeToggle(
            referenceComparison ? "Aggregated GT" : "Annotations",
            "annotations",
            true,
            !this.hasAnnotationOverlay(),
            referenceComparison
              ? "Show or hide the aggregated GT assembled from original annotations and projected into this image."
              : "Show or hide the linked annotation overlay.",
          ),
          this.makeToggle("Prediction", "prediction", Boolean(this.slot.prediction), !this.slot.prediction),
          this.makeToggle(`All predictions (${this.slot.imagePredictions.length})`, "allPredictions", false, !this.slot.imagePredictions.length),
        );
      }
      this.element.append(controls);
    }

    isLabelCard() {
      return this.slot.row === "annotation" || this.slot.row === "projection";
    }

    isAggregateCard() {
      return Boolean(this.slot.maskComparison);
    }

    hasAnnotationOverlay() {
      return this.slot.imageAnnotations.length > 0
        || this.slot.selectedAnnotations.length > 0
        || this.slot.coveragePolygons.length > 0;
    }

    makeToggle(labelText, key, checked, disabled, description = "") {
      const label = document.createElement("label");
      label.classList.toggle("disabled", disabled);
      if (description) label.title = description;
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = checked && !disabled;
      input.disabled = disabled;
      input.addEventListener("change", () => {
        this.visibility[key] = input.checked;
        this.drawOverlay();
      });
      label.append(input, document.createTextNode(labelText));
      return label;
    }

    attachImageNavigation() {
      let drag = null;
      this.stage.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        this.stage.setPointerCapture(event.pointerId);
        drag = { x: event.clientX, y: event.clientY, originX: this.zoom.x, originY: this.zoom.y, moved: false };
      });
      this.stage.addEventListener("pointermove", (event) => {
        if (!drag || this.zoom.scale <= 1) return;
        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;
        if (Math.hypot(dx, dy) > 3) drag.moved = true;
        this.zoom.x = drag.originX + dx;
        this.zoom.y = drag.originY + dy;
        this.clampZoom();
        this.applyZoom();
        this.stage.classList.add("dragging");
      });
      const finish = (event) => {
        if (!drag) return;
        const moved = drag.moved;
        drag = null;
        this.stage.classList.remove("dragging");
        if (!moved && event.type === "pointerup") {
          this.zoomAt(event.clientX, event.clientY, this.zoom.scale > 1 ? 1 : 2.5);
        }
      };
      this.stage.addEventListener("pointerup", finish);
      this.stage.addEventListener("pointercancel", finish);
      this.stage.addEventListener("wheel", (event) => {
        event.preventDefault();
        this.zoomAt(event.clientX, event.clientY, clamp(this.zoom.scale * Math.exp(-event.deltaY * 0.0015), 1, 32));
      }, { passive: false });
      this.stage.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        const bounds = this.stage.getBoundingClientRect();
        this.zoomAt(bounds.left + bounds.width / 2, bounds.top + bounds.height / 2, this.zoom.scale > 1 ? 1 : 2.5);
      });
    }

    zoomAt(clientX, clientY, nextScale) {
      const bounds = this.stage.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      if (nextScale <= 1.001) {
        this.resetZoom();
        return;
      }
      const localX = clientX - bounds.left;
      const localY = clientY - bounds.top;
      const imageX = (localX - this.zoom.x) / this.zoom.scale;
      const imageY = (localY - this.zoom.y) / this.zoom.scale;
      this.zoom.scale = nextScale;
      this.zoom.x = localX - imageX * nextScale;
      this.zoom.y = localY - imageY * nextScale;
      this.clampZoom();
      this.applyZoom();
    }

    clampZoom() {
      const width = this.stage.clientWidth;
      const height = this.stage.clientHeight;
      this.zoom.x = clamp(this.zoom.x, width * (1 - this.zoom.scale), 0);
      this.zoom.y = clamp(this.zoom.y, height * (1 - this.zoom.scale), 0);
    }

    applyZoom() {
      this.layer.style.transform = `translate(${this.zoom.x}px, ${this.zoom.y}px) scale(${this.zoom.scale})`;
      this.stage.classList.toggle("zoomed", this.zoom.scale > 1.001);
      if(this.image.complete && this.image.naturalWidth)this.drawOverlay();
    }

    resetZoom() {
      this.zoom = { scale: 1, x: 0, y: 0 };
      this.applyZoom();
    }

    traceRing(context, points, width, height) {
      if (!points || points.length < 3) return;
      context.moveTo(points[0][0] * width, points[0][1] * height);
      for (let index = 1; index < points.length; index += 1) context.lineTo(points[index][0] * width, points[index][1] * height);
      context.closePath();
    }

    drawPolygons(context, polygons, style) {
      const width = this.canvas.width;
      const height = this.canvas.height;
      context.save();
      context.lineJoin = "round";
      context.lineCap = "round";
      context.lineWidth = Math.max(2.5, width / 430) * (style.width || 1) / this.zoom.scale;
      context.strokeStyle = style.stroke;
      context.fillStyle = style.fill;
      context.setLineDash((style.dash || []).map((value) => value * Math.max(1, width / 1100) / this.zoom.scale));
      for (const polygon of polygons) {
        context.beginPath();
        for (const ring of polygon) this.traceRing(context, ring, width, height);
        context.fill("evenodd");
        context.stroke();
      }
      context.restore();
    }

    drawAnnotation(context, annotation, emphasised = false) {
      const projected = annotation.role === "projected";
      this.drawPolygons(context, [[annotation.points]], {
        stroke: projected
          ? (emphasised ? "#74c8dd" : "rgba(116,200,221,.68)")
          : (emphasised ? "#f0b55a" : "rgba(240,181,90,.68)"),
        fill: projected
          ? (emphasised ? "rgba(43,140,166,.17)" : "rgba(43,140,166,.055)")
          : (emphasised ? "rgba(240,181,90,.16)" : "rgba(240,181,90,.055)"),
        dash: projected ? [8, 5] : [],
        width: emphasised ? 1.3 : .72,
      });
    }

    drawOverlay() {
      if (!this.canvas.width) return;
      const context = this.canvas.getContext("2d");
      context.clearRect(0, 0, this.canvas.width, this.canvas.height);
      if(this.agreementMask){this.agreementMask.style.display=this.surfaceMode?'block':'none';if(this.surfaceMode){if(this.gtMask)this.gtMask.style.display='none';if(this.aggregateMask)this.aggregateMask.style.display='none';return;}}
      if(this.gtMask)this.gtMask.style.display=this.visibility.aggregateGt?'block':'none';
      if (this.isAggregateCard()) {
        if (this.aggregateMask) {
          this.aggregateMask.style.display = this.visibility.aggregatePrediction ? "block" : "none";
        }
        if (this.visibility.aggregateGt && this.slot.aggregateGtPolygons.length) {
          this.drawPolygons(context, this.slot.aggregateGtPolygons, {
            stroke: "#f0b55a",
            fill: "rgba(240,181,90,.13)",
            width: 1.3,
          });
        }
        if (this.visibility.aggregateParts && this.slot.aggregatePartPolygons.length) {
          this.drawPolygons(context, this.slot.aggregatePartPolygons, {
            stroke: "rgba(116,200,221,.98)",
            fill: "rgba(116,200,221,.035)",
            dash: [7, 4],
            width: 1.05,
          });
        }
        return;
      }
      if (this.visibility.allPredictions) {
        for (const prediction of this.slot.imagePredictions) {
          if (prediction.id === this.slot.prediction?.id) continue;
          this.drawPolygons(context, prediction.polygons, {
            stroke: prediction.outcome === "TP" ? "rgba(0,158,115,.78)" : "rgba(150,180,190,.72)",
            fill: prediction.outcome === "TP" ? "rgba(0,158,115,.08)" : "rgba(120,150,160,.06)",
            width: .72,
          });
        }
      }
      if (this.isLabelCard()) {
        const selectedIds = new Set(this.slot.selectedAnnotations.map((item) => item.id));
        if (this.visibility.allAnnotations) {
          for (const annotation of this.slot.imageOriginalAnnotations) {
            if (!selectedIds.has(annotation.id)) this.drawAnnotation(context, annotation, false);
          }
        }
        if (this.visibility.allProjections) {
          for (const annotation of this.slot.imageProjectedAnnotations) {
            if (!selectedIds.has(annotation.id)) this.drawAnnotation(context, annotation, false);
          }
        }
        if (this.visibility.annotations) {
          if (this.slot.kind === "possible_projection" && this.slot.coveragePolygons.length) {
            this.drawPolygons(context, this.slot.coveragePolygons, {
              stroke: "#74c8dd",
              fill: "rgba(43,140,166,.17)",
              dash: [8, 5],
              width: 1.3,
            });
          } else if (this.slot.selectedAnnotations.length) {
            for (const annotation of this.slot.selectedAnnotations) this.drawAnnotation(context, annotation, true);
          }
        }
      } else if (this.visibility.annotations) {
        const referenceComparison = ["reference_image_diagnostic", "superseded_audit"]
          .includes(this.slot.evaluationRole);
        const projectedFootprint = this.slot.kind === "projected_supporting_prediction"
          || this.slot.kind === "projected_footprint_overlap";
        if (referenceComparison && this.slot.coveragePolygons.length) {
          this.drawPolygons(context, this.slot.coveragePolygons, {
            stroke: "#f0b55a",
            fill: "rgba(240,181,90,.14)",
            width: 1.3,
          });
        } else if (projectedFootprint && this.slot.coveragePolygons.length) {
          this.drawPolygons(context, this.slot.coveragePolygons, {
            stroke: "#e6ab02",
            fill: "rgba(230,171,2,.10)",
            dash: [7, 5],
          });
        } else if (this.slot.imageAnnotations.length) {
          for (const annotation of this.slot.imageAnnotations) {
            if (annotation.id !== this.slot.annotation?.id) this.drawAnnotation(context, annotation, false);
          }
          if (this.slot.annotation) this.drawAnnotation(context, this.slot.annotation, true);
        } else if (this.slot.coveragePolygons.length) {
          this.drawPolygons(context, this.slot.coveragePolygons, {
            stroke: "#e6ab02",
            fill: "rgba(230,171,2,.10)",
            dash: [7, 5],
          });
        }
      }
      if (this.visibility.prediction && this.slot.prediction) {
        const nearMiss = this.slot.kind === "subthreshold_overlap"
          || this.slot.kind === "competing_unassigned"
          || this.slot.kind === "projected_footprint_overlap"
          || this.slot.kind === "individual_prediction_near_miss";
        this.drawPolygons(context, this.slot.prediction.polygons, {
          stroke: nearMiss ? "#d55e00" : "#35c895",
          fill: nearMiss ? "rgba(213,94,0,.17)" : "rgba(0,158,115,.17)",
          width: 1.15,
        });
      }
    }
  }

  function evidenceEmpty(message) {
    const empty = document.createElement("p");
    empty.className = "evidence-empty";
    empty.textContent = message;
    return empty;
  }

  function viewCount(count) {
    return `${count} ${count === 1 ? "view" : "views"}`;
  }

  function renderPredictionEvidence(gtId){
    const selection=viewSelections.regions[gtId];if(!selection)return;
    const scores=new Map(),result=window.BR05_FILTER_RESULT;
    for(let i=0;i<aggregation.observations.length;i++){const o=aggregation.observations[i],tp=o.gt_overlap?.[gtId]||0;if(tp>0&&(!result||result.observations[i]))scores.set(o.camera_id,(scores.get(o.camera_id)||0)+tp);}
    const cards=(selection.predictionCards||[]).filter(c=>scores.has(c.imageId)).sort((a,b)=>scores.get(b.imageId)-scores.get(a.imageId)||a.imageId.localeCompare(b.imageId));
    mountEvidence('#prediction-views',cards,'prediction',gtId);$('#prediction-count').textContent=viewCount(cards.length);
  }

  function renderEvidence(gtId) {
    const selection=viewSelections.regions[gtId];
    mountEvidence('#annotation-views',selection.originalAnnotationCards||[],'annotation',gtId);
    mountEvidence('#projection-views',selection.projectionCards||[],'projection',gtId);
    renderPredictionEvidence(gtId);
    mountEvidence('#aggregate-views',selection.aggregatedPredictionCard?[selection.aggregatedPredictionCard]:[],'aggregate',gtId);
    $('#annotation-count').textContent=viewCount(selection.originalAnnotationCards.length);
    $('#projection-count').textContent=viewCount(selection.projectionCards.length);

    $('#aggregate-count').textContent=selection.aggregatedPredictionCard?'1 view':'0 views';
    $('#linked-evidence-count').textContent=`${selection.originalAnnotationCards.length+selection.projectionCards.length+selection.predictionCards.length+1} linked views · native resolution`;
    $('#projection-case-warning').hidden=true;$('#aggregate-case-warning').hidden=true;
  }

  function mountEvidence(selector,cards,row,gtId) {
    const container=$(selector);container.replaceChildren();let shown=0;
    if(!cards.length){container.append(evidenceEmpty('No corresponding view in the current run.'));return;}
    const more=document.createElement('button');more.type='button';more.className='load-more-views';
    function next(){more.remove();const end=Math.min(shown+4,cards.length);for(;shown<end;shown++)container.append(new EvidenceCard(evidenceSlot(cards[shown],row,shown,gtId)).element);
      if(shown<cards.length){more.textContent=`Show more (${shown} of ${cards.length} loaded)`;container.append(more);}}
    more.onclick=next;next();
  }

  function renderDamageIndex() {
    const container = $("#damage-index");
    container.replaceChildren(...aggregation.groundTruth.map((region, index) => {
      const button = document.createElement("button");
      button.type = "button";
      const filterExcluded = state.filterActive && !state.filterLinkedGtIds.has(region.id);
      const superseded = region.referenceStatus === "superseded";
      const statusClass = superseded ? "superseded" : region.outcome;
      const publicId = displayGtId(region.id);
      button.className = `${statusClass}${index === state.regionIndex ? " active" : ""}${filterExcluded ? " filter-excluded" : ""}`;
      button.textContent = publicId.slice(3);
      const outcome = region.outcome === "recovered" ? "Associated" : "Unassociated";
      button.title = superseded
        ? `${publicId} · reference source ${region.id}; duplicate merged into ${displayGtId(region.referenceId)}; retained as an audit record`
        : `${publicId}${publicId === region.id ? "" : ` · reference source ${region.id}`} · 3D ${outcome}${filterExcluded ? " · no retained filter-linked candidate" : ""}`;
      button.setAttribute("aria-label", superseded
        ? `${publicId}, superseded reference source ${region.id} merged into ${displayGtId(region.referenceId)}`
        : `${publicId}, ${outcome} in the current retained instance analysis`);
      if (index === state.regionIndex) button.setAttribute("aria-current", "true");
      button.addEventListener("click", () => selectRegion(index, true));
      return button;
    }));
  }

  let scene = null;

  function updateRegionPosition() {
    const selected = aggregation.groundTruth[state.regionIndex]; if(!selected)return;
    const isSuperseded = selected.referenceStatus === "superseded";
    const cohort = isSuperseded ? supersededGroundTruth : referenceGroundTruth;
    const position = cohort.findIndex((item) => item.id === selected.id) + 1;
    let label = isSuperseded
      ? `Submitted duplicate record ${position} of ${cohort.length}`
      : `3D damage instance ${position} of ${cohort.length}`;
    if (state.filterActive) {
      const linked = referenceGroundTruth.filter((item) => state.filterLinkedGtIds.has(item.id));
      const linkedPosition = linked.findIndex((item) => item.id === selected.id);
      label += !linked.length
        ? " · 0 filter-linked"
        : linkedPosition >= 0
        ? ` · ${linkedPosition + 1} of ${linked.length} filter-linked`
        : ` · outside ${linked.length} filter-linked`;
    }
    $("#region-position").textContent = label;
  }

  function renderOutcomeCallout(region) {
    const m=region.segmentation,callout=$('#outcome-callout');callout.hidden=false;callout.className='outcome-callout';
    $('#outcome-callout-title').textContent='3D surface segmentation';
    const fp=m.fp_area_m2==null?'shared at association-group level':m.fp_area_m2.toFixed(4)+' m²';
    $('#outcome-callout-text').textContent=`Found ${m.tp_area_m2.toFixed(4)} m² (${formatMetricPercent(m.coverage)}), missed ${m.fn_area_m2.toFixed(4)} m². False Positive area: ${fp}. ${m.iou==null?'This instance shares predictions; use the group metrics in the analysis table.':`IoU ${formatMetricPercent(m.iou)} · Dice ${formatMetricPercent(m.dice)}.`} Instance association: ${region.outcome==='recovered'?'associated':'unassociated'} under the retained detection policy.`;
    if(m.fp_area_m2==null){const c=region.associationMetrics;$('#outcome-callout-text').textContent+=` Shared group (${region.associationGtIds.join(', ')}): found ${c.tp_area_m2.toFixed(4)} m², missed ${c.fn_area_m2.toFixed(4)} m², prediction-only ${c.fp_area_m2.toFixed(4)} m²; IoU ${formatMetricPercent(c.iou)}, Dice ${formatMetricPercent(c.dice)}. Selected agreement shows this instance's found/missed surface and the group's excess.`;}
  }

  function selectRegion(index,focus=false) {
    if(!aggregation.groundTruth.length)return;
    state.regionIndex=(index+aggregation.groundTruth.length)%aggregation.groundTruth.length;const region=aggregation.groundTruth[state.regionIndex];
    $('#candidate-select').value='';if(scene)scene.inspectIndex=null;$('#candidate-inspection').hidden=true;updateReviewActions();
    updateRegionPosition();$('#region-title').textContent=displayGtId(region.id);const pill=$('#region-status');pill.className='status-pill '+(region.segmentation.coverage>0?'recovered':'missed');pill.textContent=`${formatMetricPercent(region.segmentation.coverage)} surface found`;
    const note=$('#region-merge-note');note.hidden=false;note.textContent=`${region.sourceCameras.length} source photographs · ${region.analysisPredictionIds.length} baseline-overlap 3D groups`;
    $('#correction-warning').hidden=true;renderDamageIndex();renderEvidence(region.id);renderOutcomeCallout(region);
    if(scene){if(focus)$('#agreement-scope').value='selected';scene.setSelected(state.regionIndex,focus);}
  }

  function moveRegion(direction) {
    const count = aggregation.groundTruth.length;
    if (state.filterActive && !state.filterLinkedGtIds.size) return;
    for (let step = 1; step <= count; step += 1) {
      const index = (state.regionIndex + direction * step + count * 2) % count;
      if (!state.filterActive || state.filterLinkedGtIds.has(aggregation.groundTruth[index].id)) {
        selectRegion(index, true);
        return;
      }
    }
  }

  const FILTER_DEFINITIONS = [
    {
      key: "confidence",
      label: "Region score",
      subtitle: "Maximum contributing region mean",
      scale: "linear",
      format: (value) => value.toFixed(3),
      suffix: "",
      groundTruth: [],
    },
    {
      key: "polygonPixels",
      label: "Polygon size",
      subtitle: "Largest contributing 2D polygon",
      scale: "log",
      format: (value) => formatInteger(value),
      suffix: " px²",
      groundTruth: referenceGroundTruth.map((region) => {
        const annotation = benchmarkRegionById.get(region.id).annotationIds
          .map((id) => annotationById.get(id))
          .reduce((best, item) => !best || ringArea(item.points) > ringArea(best.points) ? item : best, null);
        return ringArea(annotation.points) * REFERENCE_IMAGE_PIXELS;
      }),
    },
    {
      key: "areaCm2",
      label: "Surface area",
      subtitle: "Aggregated 3D support",
      scale: "log",
      format: (value) => value < 0.01 ? value.toFixed(4) : (value < 1 ? value.toFixed(3) : value.toLocaleString("en-US", { maximumFractionDigits: 1 })),
      suffix: " cm²",
      groundTruth: referenceGroundTruth.map((region) => region.areaCm2),
    },
    {
      key: "views",
      label: "Views per 3D damage",
      subtitle: "Distinct supporting cameras",
      scale: "log",
      format: (value) => formatInteger(value),
      suffix: " views",
      groundTruth: referenceGroundTruth.map((region) => benchmarkRegionById.get(region.id).imageIds.length),
    },
  ];

  function transformed(definition, value) {
    return definition.scale === "log" ? Math.log(Math.max(value, Number.MIN_VALUE)) : value;
  }

  function actualValue(definition, sliderValue) {
    const fraction = sliderValue / 1000;
    const transformedValue = definition.transformedMinimum + fraction * (definition.transformedMaximum - definition.transformedMinimum);
    return definition.scale === "log" ? Math.exp(transformedValue) : transformedValue;
  }

  function sliderValue(definition, value) {
    const span = definition.transformedMaximum - definition.transformedMinimum;
    if (!span) return 0;
    return clamp(Math.round((transformed(definition, value) - definition.transformedMinimum) / span * 1000), 0, 1000);
  }

  function histogramCounts(definition, values, binCount) {
    const counts = new Array(binCount).fill(0);
    for (const value of values) {
      const position = clamp(Math.floor(sliderValue(definition, value) / 1000 * binCount), 0, binCount - 1);
      counts[position] += 1;
    }
    return counts;
  }

  function buildFilters() {
    const filterGrid = $("#filter-grid");
    const overlapCandidates = candidates.filter((item) => diagnosticOverlapIds.has(item.id));
    const matchedCandidates = candidates.filter((item) => item.automaticMatch);
    for (const definition of FILTER_DEFINITIONS) {
      const values = candidates.map((item) => Number(item[definition.key]));
      definition.minimum = Math.min(...values);
      definition.maximum = Math.max(...values);
      definition.transformedMinimum = transformed(definition, definition.minimum);
      definition.transformedMaximum = transformed(definition, definition.maximum);
      definition.low = 0;
      definition.high = 1000;

      const card = document.createElement("section");
      card.className = "filter-card";
      const title = document.createElement("div");
      title.className = "filter-title";
      const label = document.createElement("label");
      label.textContent = definition.label;
      const output = document.createElement("output");
      title.append(label, output);
      const subtitle = document.createElement("div");
      subtitle.className = "filter-subtitle";
      subtitle.textContent = definition.subtitle;
      const histogram = document.createElement("div");
      histogram.className = "histogram";
      histogram.setAttribute("role", "img");
      histogram.setAttribute("aria-label", `${definition.label} distribution for candidates, diagnostic ground-truth overlaps, automatic matches, and ground truth where defined`);

      const binCount = 24;
      const allCounts = histogramCounts(definition, values, binCount);
      const overlapCounts = histogramCounts(definition, overlapCandidates.map((item) => Number(item[definition.key])), binCount);
      const matchedCounts = histogramCounts(definition, matchedCandidates.map((item) => Number(item[definition.key])), binCount);
      const gtCounts = histogramCounts(definition, definition.groundTruth, binCount);
      const maxima = [Math.max(1, ...allCounts), Math.max(1, ...overlapCounts), Math.max(1, ...matchedCounts), Math.max(1, ...gtCounts)];
      definition.bins = [];
      for (let index = 0; index < binCount; index += 1) {
        const bin = document.createElement("span");
        bin.className = "hist-bin";
        for (const [layer, counts, maximum] of [
          ["all", allCounts, maxima[0]],
          ["overlap", overlapCounts, maxima[1]],
          ["matched", matchedCounts, maxima[2]],
          ["ground-truth", gtCounts, maxima[3]],
        ]) {
          const bar = document.createElement("i");
          bar.className = `hist-bar ${layer}`;
          bar.style.height = counts[index] ? `${Math.max(3, counts[index] / maximum * 100)}%` : "0";
          if (!counts[index]) bar.hidden = true;
          bin.append(bar);
        }
        histogram.append(bin);
        definition.bins.push(bin);
      }

      const range = document.createElement("div");
      range.className = "range-stack";
      const rail = document.createElement("span");
      rail.className = "range-rail";
      const fill = document.createElement("span");
      fill.className = "range-fill";
      const minimumInput = document.createElement("input");
      minimumInput.type = "range";
      minimumInput.min = "0";
      minimumInput.max = "1000";
      minimumInput.value = "0";
      minimumInput.className = "range-min";
      minimumInput.setAttribute("aria-label", `Minimum ${definition.label}`);
      const maximumInput = document.createElement("input");
      maximumInput.type = "range";
      maximumInput.min = "0";
      maximumInput.max = "1000";
      maximumInput.value = "1000";
      maximumInput.className = "range-max";
      maximumInput.setAttribute("aria-label", `Maximum ${definition.label}`);
      range.append(rail, fill, minimumInput, maximumInput);
      card.append(title, subtitle, histogram, range);
      filterGrid.append(card);
      definition.output = output;
      definition.fill = fill;
      definition.minimumInput = minimumInput;
      definition.maximumInput = maximumInput;

      minimumInput.addEventListener("input", () => {
        const requested = Number(minimumInput.value);
        definition.low = Math.min(requested, definition.high);
        minimumInput.value = String(definition.low);
        updateFilterPresentation(definition);
        scheduleFilterApplication();
      });
      maximumInput.addEventListener("input", () => {
        const requested = Number(maximumInput.value);
        definition.high = Math.max(requested, definition.low);
        maximumInput.value = String(definition.high);
        updateFilterPresentation(definition);
        scheduleFilterApplication();
      });
      updateFilterPresentation(definition);
    }
  }

  function updateFilterPresentation(definition) {
    const low = actualValue(definition, definition.low);
    const high = actualValue(definition, definition.high);
    definition.output.textContent = `${definition.format(low)}–${definition.format(high)}${definition.suffix}`;
    definition.fill.style.left = `${definition.low / 10}%`;
    definition.fill.style.right = `${100 - definition.high / 10}%`;
    definition.bins.forEach((bin, index) => {
      const start = index / definition.bins.length * 1000;
      const end = (index + 1) / definition.bins.length * 1000;
      bin.classList.toggle("outside", end < definition.low || start > definition.high);
    });
  }

  let filterFrame = 0;
  function scheduleFilterApplication() {
    cancelAnimationFrame(filterFrame);
    filterFrame = requestAnimationFrame(applyFilters);
  }

  function applyFilters() {
    state.filteredCandidateIndices = candidates.filter((candidate) => FILTER_DEFINITIONS.every((definition) => {
      const value = Number(candidate[definition.key]);
      const minimum = actualValue(definition, definition.low);
      const maximum = actualValue(definition, definition.high);
      return value >= minimum * (1 - 1e-12) && value <= maximum * (1 + 1e-12);
    })).map((candidate) => candidate.index);
    const filteredIds = new Set(state.filteredCandidateIndices.map((index) => candidates[index].id));
    const retainedAccepted = aggregation.validPredictions.filter((item) => filteredIds.has(item.id));
    const recoveredGtIds = new Set(retainedAccepted
      .flatMap((item) => item.gtIds)
      .map(referenceGtId)
      .filter((gtId) => referenceGtIds.has(gtId)));
    const retainedAssociations = aggregation.associations.filter((item) => filteredIds.has(item.predictionId));
    const overlapCandidateIds = new Set(retainedAssociations.map((item) => item.predictionId));
    const overlapGtIds = new Set(retainedAssociations
      .map((item) => referenceGtId(item.gtId))
      .filter((gtId) => referenceGtIds.has(gtId)));
    state.filterActive = FILTER_DEFINITIONS.some((definition) => definition.low > 0 || definition.high < 1000);
    state.filterLinkedGtIds = state.filterActive
      ? overlapGtIds
      : new Set(referenceGtIds);
    const count = state.filteredCandidateIndices.length;
    $("#filter-summary").textContent = `${count.toLocaleString("en-US")} / ${candidates.length.toLocaleString("en-US")} candidates · ${overlapGtIds.size} / ${referenceGroundTruth.length} merged GT with overlap`;
    $("#candidate-summary").textContent = `${count.toLocaleString("en-US")} clipped surfaces · ${retainedAccepted.length} associated · ${recoveredGtIds.size}/${referenceGroundTruth.length} merged GT retained`;
    $("#filter-summary").title = `${overlapCandidateIds.size} retained candidates have an exported candidate–GT association. Filters do not recompute the frozen surface or instance metrics.`;
    if (scene) scene.setCandidateFilter(state.filteredCandidateIndices);
    renderDamageIndex();
    updateRegionPosition();
  }

  function resetFilters() {
    for (const definition of FILTER_DEFINITIONS) {
      definition.low = 0;
      definition.high = 1000;
      definition.minimumInput.value = "0";
      definition.maximumInput.value = "1000";
      updateFilterPresentation(definition);
    }
    applyFilters();
  }

  async function initialise() {
    $('#candidate-summary').textContent='Loading clipped surfaces and source-mesh depth…';
    const entries=Object.entries(aggregation.binary);
    window.BR05_BINARY=Object.fromEntries(await Promise.all(entries.map(async([key,url])=>{const r=await fetch(url);if(!r.ok)throw new Error('Missing geometry '+url);const bytes=await r.arrayBuffer();return[key,new (window[aggregation.binaryTypes[key]||'Float32Array'])(bytes)];})));
    renderPaperMetrics();$('#reference-gt-count').textContent=aggregation.groundTruth.length;$('#two-d-prediction-count').textContent=benchmark.predictions.length.toLocaleString('en-US');
    $('#candidate-count').textContent=candidates.length.toLocaleString('en-US');$('#correction-warning').hidden=true;
    $('#filter-scope').textContent=`All ${candidates.length.toLocaleString()} clipped 3D components from ${candidatePayload.summary.predictionImages} calibrated photographs. Export reviewed 3D ZIP to save filtered predictions separately. ${aggregation.hasRegionConfidence ? 'Region scores are model means.' : 'The input contains binary masks.'}`;
    scene=new SceneViewer($('#scene'));buildFilters();applyFilters();selectRegion(0,false);scene.fitAll();
    $('#full-model').onclick=()=>scene.fitAll();$('#focus-region').onclick=()=>{if(scene.inspectIndex!==null)focusCandidate(scene.inspectIndex);else scene.focusSelected();};
    const layers=()=>scene.setLayerVisibility({showActiveGt:$('#layer-active-gt').checked,showActivePrediction:scene.inspectIndex!==null,showAllGt:$('#layer-all-gt').checked,showFilteredPredictions:$('#layer-all-predictions').checked});
    for(const id of ['layer-active-gt','layer-all-gt','layer-all-predictions'])$('#'+id).onchange=layers;
    const opacity=()=>{$('#layer-filtered-opacity-value').value=$('#layer-filtered-opacity').value+'%';scene.setOverviewOpacity(Number($('#layer-filtered-opacity').value)/100);};$('#layer-filtered-opacity').oninput=opacity;layers();opacity();
    for(const id of ['surface-agreement','agreement-scope','agreement-tp','agreement-fn','agreement-fp','agreement-prediction'])$('#'+id).onchange=()=>scene.draw();
    $('#reset-filters').onclick=resetFilters;
    document.addEventListener('keydown',e=>{if(e.target.closest('input,button,summary,select,textarea,[contenteditable]'))return;if(e.key==='ArrowLeft')moveRegion(-1);if(e.key==='ArrowRight')moveRegion(1);});
    const candidateSelect=$('#candidate-select');for(const row of aggregation.candidateDetails){const option=document.createElement('option');option.value=row.index;option.textContent=`${row.id} · ${row.prediction_area_m2.toFixed(4)} m² · ${formatMetricPercent(row.precision)} reference overlap`;candidateSelect.append(option);}candidateSelect.onchange=()=>{if(candidateSelect.value!=='')inspectCandidate(Number(candidateSelect.value));};
    const det=aggregation.detection;$('#retained-detection').innerHTML=`<p>Many-to-many: ${det.inspector_many_to_many_metrics.matched_ground_truth_region_count} / ${aggregation.groundTruth.length} reference groups overlap predictions. Reference is partially annotated.</p><table><thead><tr><th>One-to-one IoU</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr></thead><tbody>${Object.entries(det.one_to_one_metrics.thresholds).map(([t,r])=>`<tr><td>${t}</td><td>${r.true_positive_instances}</td><td>${r.false_positive_instances}</td><td>${r.false_negative_instances}</td><td>${formatMetricPercent(r.precision)}</td><td>${formatMetricPercent(r.recall)}</td></tr>`).join('')}</tbody></table>`;
    window.br05Reviewer={scene,aggregation,benchmark,selectRegion,inspectCandidate,version:3,evidenceClass:EvidenceCard};
    await installExplorationV3();
    if(!aggregation.groundTruth.length){$('#surface-agreement').checked=false;if(candidates.length)inspectCandidate(0);}
  }

  function focusCandidate(index){const r=aggregation.candidateDetails[index];scene.target=[...r.focus];scene.distance=Math.max(.25,r.focusRadius*7);const d=r.viewDirection;scene.yaw=Math.atan2(d[1],d[0]);scene.pitch=clamp(Math.asin(d[2]),-1.42,1.42);scene.draw();}
  function inspectCandidate(index){const r=aggregation.candidateDetails[index];scene.inspectIndex=index;$('#surface-agreement').checked=false;scene.rebuildActiveGeometry();focusCandidate(index);
    $('#region-title').textContent=r.id;$('#region-position').textContent=`3D prediction ${index+1} of ${candidates.length}`;$('#region-status').className='status-pill';$('#region-status').textContent=aggregation.groundTruth.length ? formatMetricPercent(r.precision)+' reference overlap' : 'Prediction';
    $('#region-merge-note').textContent=`${r.sourceCameras.length} contributing photographs · ${aggregation.hasRegionConfidence ? 'max region score '+r.score.toFixed(3) : 'binary mask'}`;
    $('#candidate-select').value=String(index);$('#candidate-inspection').hidden=false;updateReviewActions();$('#outcome-callout-title').textContent='Prediction surface';$('#outcome-callout-text').textContent=`Area ${r.prediction_area_m2.toFixed(4)} m² · overlap ${r.tp_area_m2.toFixed(4)} m² · prediction-only ${r.fp_area_m2.toFixed(4)} m². Excess is relative to the supplied partial reference.`;
    const cards=r.sourceCameras.map(cid=>({kind:'current_predictions_frame',imageId:cid,predictionMaskDataUri:`/api/v2/prediction-mask/${cid}/full.png`}));mountEvidence('#prediction-views',cards,'prediction',r.id);
    $('#prediction-count').textContent=viewCount(cards.length);for(const id of ['annotation-views','projection-views','aggregate-views'])$('#'+id).replaceChildren();for(const id of ['annotation-count','projection-count','aggregate-count'])$('#'+id).textContent='0 views';$('#linked-evidence-count').textContent=`${cards.length} current contributing views`;}

  let filterMeta=null,filterWorker=null,filterSequence=0,filterConfig={state:0,minArea:0,minViews:1,minBestConfidence:0,minAngle:0,minMapped:0};
  let filterWaiters=new Map(),latestFilterSequence=0,filterControls={};
  const v3Evidence=new Set(),v3Palette={prediction:'#0072B2',tp:'#009E73',fn:'#D55E00',gt:'#F0E442',ignore:'#808080'};
  const areaText=x=>x<.0001?x.toExponential(2):x.toFixed(x<.01?5:4);
  const percentText=x=>(100*x).toFixed(2)+'%';
  const excludedGroups = new Set();
  let activeSequence = 0, exporting = false;
  function updateReviewActions(){
    const index=scene?.inspectIndex, group=$('#review-toggle-group'), result=window.BR05_FILTER_RESULT;
    group.disabled=index==null || !result;
    group.textContent=excludedGroups.has(index)?'Restore group':'Exclude group';
    $('#review-restore-all').disabled=!excludedGroups.size;
    $('#review-export').disabled=exporting || !activeSequence || activeSequence!==latestFilterSequence;
    if(!result)return;
    $('#review-count').textContent=result.retained_groups.toLocaleString()+' of '+filterMeta.groups.toLocaleString()+' groups retained · '+excludedGroups.size+' manually excluded';
    if(index!=null)$('#region-status').textContent=excludedGroups.has(index)?'Manually excluded':result.groups[index]?'Retained':'Hidden by filters';
  }
  function toggleGroup(index){
    if(excludedGroups.has(index))excludedGroups.delete(index);else excludedGroups.add(index);
    const option=$('#candidate-select').options[index+1];
    option.textContent=(excludedGroups.has(index)?'Excluded · ':'')+option.textContent.replace(/^Excluded · /,'');
  }
  function currentQuery(gtId){
    const c=filterConfig, relevant=reviewRegionById.get(gtId)?.segmentation?.prediction_indexes || [];
    return new URLSearchParams({state:c.state,area:c.minArea,views:c.minViews,best:c.minBestConfidence,
      angle:c.minAngle,mapped:c.minMapped,excluded:relevant.filter(i=>excludedGroups.has(i)).join(',')}).toString();
  }
  async function exportReviewed(){
    if(exporting || !activeSequence || activeSequence!==latestFilterSequence)return;
    const {state,minArea,minViews,minBestConfidence,minAngle,minMapped}=filterConfig;
    const settings={minArea,minViews,minBestConfidence,minAngle,minMapped,excludedGroups:[...excludedGroups],
      minPixels:filterMeta.pixels[Math.floor(state/filterMeta.confidence.length)],
      minRegionConfidence:filterMeta.confidence[state%filterMeta.confidence.length]};
    const status=$('#review-export-status'),sequence=activeSequence;
    exporting=true;updateReviewActions();status.textContent='Writing the reviewed 3D ZIP…';
    try{
      const response=await fetch('/api/v3/export-reviewed',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify(settings)});
      if(!response.ok)throw Error((await response.json()).error || 'Review export failed.');
      const zip=await response.blob(),link=document.createElement('a');
      link.href=URL.createObjectURL(zip);
      link.download=decodeURIComponent(response.headers.get('Content-Disposition').split("UTF-8''")[1]);
      link.click();setTimeout(()=>URL.revokeObjectURL(link.href),60000);
      status.textContent='Saved '+link.download+(sequence!==latestFilterSequence?'. Export again to include later changes.':'');
    }catch(error){status.textContent=error.message;}
    finally{exporting=false;updateReviewActions();}
  }
  function setLiveFilters(config={}){
    filterConfig={...filterConfig,...config};latestFilterSequence=++filterSequence;
    filterConfig.excludedGroups=[...excludedGroups];
    if(!exporting)$('#review-export-status').textContent='';
    updateReviewActions();
    filterWorker.postMessage({type:'calculate',sequence:latestFilterSequence,config:filterConfig});
    return new Promise(resolve=>filterWaiters.set(latestFilterSequence,resolve));
  }
  function sliderControl(parent,{key,label,values,min=0,max=1,step=.01,baseline=0,format=String,info,disabled=false}){
    const card=document.createElement('div');card.className='v3-filter-control';
    const heading=document.createElement('label');heading.className='v3-slider-label';heading.textContent=label;const output=document.createElement('output');heading.append(output);
    const help=document.createElement('span');help.className='v3-filter-info';help.textContent='i';help.tabIndex=0;help.title=info+' Used setting: '+format(baseline)+'.';heading.append(help);
    const track=document.createElement('div');track.className='v3-slider-track';const input=document.createElement('input');input.type='range';input.id='filter-'+key;input.setAttribute('aria-label',label);
    input.min=values?0:min;input.max=values?values.length-1:max;input.step=values?1:step;input.disabled=disabled;
    const baseIndex=values?values.indexOf(baseline):baseline;input.value=baseIndex;
    const marker=document.createElement('span');marker.className='v3-used-marker';marker.style.left=`calc(8px + (100% - 16px) * ${(baseIndex-Number(input.min))/(Number(input.max)-Number(input.min))})`;marker.title='Used setting: '+format(baseline);track.append(input,marker);
    const foot=document.createElement('div');foot.className='v3-used-setting';foot.textContent='Used: '+format(baseline);card.append(heading,track,foot);parent.append(card);
    const control={input,values,output,value:()=>values?values[Number(input.value)]:Number(input.value),set(value){input.value=values?Math.max(0,values.indexOf(value)):value;output.value=format(this.value())}};
    input.oninput=()=>{output.value=format(control.value());collectFilters()};control.set(baseline);filterControls[key]=control;return control;
  }
  function collectFilters(){const p=filterControls.minPixels.value(),q=filterControls.minRegionConfidence.value();const state=filterMeta.pixels.indexOf(p)*filterMeta.confidence.length+filterMeta.confidence.indexOf(q);
    const config={state};for(const key of ['minArea','minViews','minBestConfidence','minAngle','minMapped'])config[key]=filterControls[key].value();setLiveFilters(config);}
  function applyPreset(settings){for(const [key,control]of Object.entries(filterControls))if(key!=='pixelThreshold')control.set(settings[key]??filterMeta.baseline_settings[key]);collectFilters()}
  async function installExplorationV3(){
    filterMeta=await (await fetch('/analysis/exploration_v3/filter-cache.json')).json();const bytes=await (await fetch(filterMeta.binary)).arrayBuffer();
    filterWorker=new Worker('assets/filter-worker.js');
    await new Promise(resolve=>{filterWorker.onmessage=e=>{if(e.data.type==='ready')resolve()};filterWorker.postMessage({type:'init',meta:filterMeta,buffer:bytes},[bytes]);});
    filterWorker.onmessage=e=>{const m=e.data;if(m.type!=='result')return;const waiter=filterWaiters.get(m.sequence);if(waiter){waiter(m.result);filterWaiters.delete(m.sequence)}if(m.sequence!==latestFilterSequence)return;
      activeSequence=m.sequence;window.BR05_FILTER_RESULT=m.result;window.br05Reviewer.filterResult=m.result;window.br05Reviewer.filterConfig={...filterConfig};window.br05Reviewer.filterLatencyMs=m.elapsedMs;
      scene.updateObservationMask();scene.draw();renderLiveMetrics(m.result,m.elapsedMs);updateReviewActions();renderDamageIndex();if(scene.inspectIndex===null)renderPredictionEvidence(aggregation.groundTruth[scene.selected]?.id);if(scene.inspectIndex===null)renderOutcomeCallout(aggregation.groundTruth[scene.selected]);
      for(const card of [...v3Evidence]){if(!card.element.isConnected){v3Evidence.delete(card);continue;}card.drawOverlay();if(card.scheduleSurfaceReload)card.scheduleSurfaceReload();}
      for(const [sequence,resolve]of filterWaiters)if(sequence<m.sequence){resolve(m.result);filterWaiters.delete(sequence)}
    };
    const dock=$('#v3-filter-dock'),toggle=$('#v3-filter-toggle');toggle.onclick=()=>{const open=dock.classList.toggle('open');$('.workspace').classList.toggle('filters-open',open);toggle.setAttribute('aria-expanded',String(open));toggle.title=open?'Collapse exploratory filters':'Expand exploratory filters';};
    const native=$('#v3-image-filters'),group=$('#v3-group-filters'),extra=$('#v3-extra-filters');
    sliderControl(native,{key:'minPixels',label:'Min region size (pixels)',values:filterMeta.pixels,baseline:filterMeta.baseline_settings.minPixels,format:x=>x.toLocaleString(),info:'Native full-frame region area. Zero keeps all regions present in the saved projection.'});
    sliderControl(native,{key:'minRegionConfidence',label:'Min region mean score',values:filterMeta.confidence,baseline:0,format:x=>x?x.toFixed(3):'Off',info:'Discard individual image regions before 3D aggregation. This is an uncalibrated region mean, not a per-pixel probability threshold.'});
    sliderControl(native,{key:'pixelThreshold',label:'Model pixel threshold (fixed)',min:0,max:1,baseline:.5,format:x=>x.toFixed(2),disabled:true,info:'Original inference used 0.5. Per-pixel probabilities were not exported, so this threshold requires new inference and is not adjustable here.'});
    sliderControl(group,{key:'minArea',label:'Min group surface area (m²)',values:[0,.000001,.0000025,.000005,.00001,.000025,.00005,.0001,.00025,.0005,.001,.0025,.005,.01,.025,.05,.1,.25,.5,1],baseline:0,format:x=>x?areaText(x):'Off',info:'Area of the surviving clipped observations, deduplicated inside each original 3D proposal group.'});
    sliderControl(group,{key:'minViews',label:'Min distinct photographs',min:1,max:50,step:1,baseline:1,format:x=>String(x),info:'Recomputed after image-region filtering. Nearby photographs can be correlated; this is a distinct-camera count, not proof of independent evidence.'});
    sliderControl(group,{key:'minBestConfidence',label:'Min highest observation score',baseline:0,format:x=>x?x.toFixed(2):'Off',info:'A 3D group survives if its highest remaining region mean reaches this value. Other surviving observations remain available to the group.'});
    sliderControl(extra,{key:'minAngle',label:'Min view angular span',min:0,max:120,step:1,baseline:0,format:x=>x+'°',info:'Largest angle between contributing camera directions around the group. A simple exploratory proxy for view diversity.'});
    sliderControl(extra,{key:'minMapped',label:'Min best mapped fraction',baseline:0,format:x=>x?percentText(x):'Off',info:'At least one remaining observation must map this fraction of its parent image-region pixels to the mesh.'});
    const optimization=await (await fetch('/analysis/exploration_v3/optimization.json')).json();window.br05Reviewer.optimization=optimization;
    $('#v3-reset').onclick=()=>applyPreset(filterMeta.baseline_settings);$('#v3-protected-preset').onclick=()=>applyPreset(optimization.selected.settings);$('#v3-strict-preset').onclick=()=>applyPreset(optimization.strict.settings);$('#v3-global-preset').onclick=()=>applyPreset(optimization.global_only.settings);
    $('#v3-exploration-note').textContent='Export reviewed 3D ZIP records these filters and any manual exclusions. Used settings resets only the sliders.';
    $('#review-toggle-group').onclick=()=>{if(scene.inspectIndex!=null){toggleGroup(scene.inspectIndex);setLiveFilters();}};
    $('#review-restore-all').onclick=()=>{for(const index of [...excludedGroups])toggleGroup(index);setLiveFilters();};
    $('#review-export').onclick=exportReviewed;
    const modelReady=setLiveFilters({state:0,minArea:0,minViews:1,minBestConfidence:0,minAngle:0,minMapped:0});
    for(const id of ['surface-agreement','agreement-scope','agreement-tp','agreement-fn','agreement-fp','agreement-prediction'])$('#'+id).onchange=()=>{scene.updateObservationMask();scene.draw()};
    window.br05Reviewer.version=3;window.br05Reviewer.setFilters=setLiveFilters;window.br05Reviewer.applyPreset=applyPreset;window.br05Reviewer.filterMeta=filterMeta;window.br05Reviewer.palette=v3Palette;
    window.br05Reviewer.redrawEvidence=()=>{for(const card of v3Evidence)if(card.element.isConnected)card.drawV3Evidence()};
    window.br05Reviewer.evidenceCards=v3Evidence;window.br05Reviewer.revision='2026-10-30.1-labell3d-0.9.5';
    await modelReady;installEvidenceV3();window.br05Reviewer.ready=true;
  }
  function renderLiveMetrics(result,latency){
    $('#global-surface-metrics').innerHTML='<table>'+[['Reference area',result.gt_area_m2.toFixed(6)+' m²'],['Prediction area',result.prediction_area_m2.toFixed(6)+' m²'],['True Positive area',result.tp_area_m2.toFixed(6)+' m²'],['False Negative area',result.fn_area_m2.toFixed(6)+' m²'],['False Positive area',result.fp_area_m2.toFixed(6)+' m²'],['Reference precision',percentText(result.precision)],['Area recall',percentText(result.recall)],['Surface IoU',percentText(result.iou)],['Surface Dice',percentText(result.dice)]].map(([name,value])=>`<tr><th>${name}</th><td>${value}</td></tr>`).join('')+'</table>';
    $('#paper-2d-metrics').textContent=`IoU ${percentText(result.iou)} · Dice ${percentText(result.dice)}`;$('#paper-3d-metrics').textContent=`Found ${percentText(result.recall)} · ${result.tp_area_m2.toFixed(3)} / ${result.gt_area_m2.toFixed(3)} m²`;
    const base=filterMeta.baseline,change=100*(result.recall-base.recall);
    $('#v3-live-metrics').innerHTML=`<dl><dt>Reference precision</dt><dd>${percentText(result.precision)}</dd><dt>Area recall</dt><dd>${percentText(result.recall)} <small>(${change>=0?'+':''}${change.toFixed(2)} pp)</small></dd><dt>Found</dt><dd>${result.tp_area_m2.toFixed(4)} m²</dd><dt>Missed</dt><dd>${result.fn_area_m2.toFixed(4)} m²</dd><dt>Prediction-only</dt><dd>${result.fp_area_m2.toFixed(4)} m²</dd><dt>Retained groups</dt><dd>${result.retained_groups.toLocaleString()} / ${filterMeta.groups.toLocaleString()}</dd></dl><small>Precomputed ownership atoms · ${latency.toFixed(1)} ms metric update</small>`;
    $('#candidate-summary').textContent=`${result.retained_groups.toLocaleString()} prediction groups · ${result.retained_observations.toLocaleString()} observations`;
    if(scene.inspectIndex!==null){$('#region-status').textContent=result.groups[scene.inspectIndex]?'Retained by filters':'Hidden by filters';return;}
    const region=aggregation.groundTruth[scene.selected];if(!region)return;$('#region-status').textContent=percentText(result.gtCoverage[scene.selected])+' surface found';
  }
  function renderOutcomeCallout(region){
    if(!region)return;
    const result=window.BR05_FILTER_RESULT,index=aggregation.groundTruth.indexOf(region),m=region.segmentation;
    const tp=result?result.gtTP[index]:m.tp_area_m2,area=m.gt_area_m2,coverage=tp/area;
    $('#outcome-callout').hidden=false;$('#outcome-callout-title').textContent='3D surface segmentation';
    $('#outcome-callout-text').textContent=`Found ${tp.toFixed(4)} m² (${percentText(coverage)}), missed ${(area-tp).toFixed(4)} m². Baseline coverage ${percentText(m.coverage)}. GT outline stays yellow and visible above every layer. Global excess is deduplicated across shared groups.`;
    $('#region-status').className='status-pill '+(coverage>0?'recovered':'missed');$('#region-status').textContent=percentText(coverage)+' surface found';
  }
  function renderDamageIndex(){const container=$('#damage-index');container.replaceChildren();const result=window.BR05_FILTER_RESULT;aggregation.groundTruth.forEach((region,i)=>{const button=document.createElement('button');const coverage=result?result.gtCoverage[i]:region.segmentation.coverage;button.type='button';button.className='damage-button '+(coverage>0?'recovered':'missed')+(i===state.regionIndex?' active':'');button.textContent=region.id.split('-')[1];button.title=`${region.id}: ${percentText(coverage)} surface found`;button.setAttribute('aria-label',button.title);button.onclick=()=>selectRegion(i,true);container.append(button);});}
  function activatePrediction(group){
    const gt=aggregation.groundTruth.map((row,index)=>({index,area:aggregation.observations.reduce((sum,o)=>sum+(o.group===group?(o.gt_overlap?.[row.id]||0):0),0)})).sort((a,b)=>b.area-a.area)[0];
    if(gt?.area>0)selectRegion(gt.index,false);else inspectCandidate(group);
  }
  function sourcePolygons(region) {
    return region.polygons ?? region.polygon_parts.map(ring => [ring]);
  }
  function containsRing(ring,x,y){let inside=false;for(let i=0,j=ring.length-1;i<ring.length;j=i++){const a=ring[i],b=ring[j];if((a[1]>y)!==(b[1]>y)&&x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])inside=!inside;}return inside;}
  function containsPolygons(polygons,x,y){return polygons?.some(rings=>rings.length&&containsRing(rings[0],x,y)&&!rings.slice(1).some(r=>containsRing(r,x,y)));}
  EvidenceCard.prototype.installImageActions=function(){
    const key='labell3d.review.image-options.'+this.slot.image.id;
    try{this.imageOptions=JSON.parse(localStorage.getItem(key)||'{}');}catch{this.imageOptions={};}
    this.loadImageOptions=async()=>{if(this.imageOptionsData)return;try{const r=await fetch('/api/v3/image-options/'+this.slot.image.id);if(!r.ok)throw Error(r.status);this.imageOptionsData=await r.json();this.drawV3Evidence();}catch(e){this.stage.dataset.overlayStatus='Image options: '+e.message;}};
    if(this.imageOptions.quality||this.imageOptions.grid)this.loadImageOptions();
    this.stage.addEventListener('contextmenu',event=>{
      event.preventDefault();document.querySelector('.review-image-menu')?.remove();
      const menu=document.createElement('div');menu.className='review-image-menu';menu.setAttribute('role','menu');menu.style.left=Math.min(event.clientX,innerWidth-300)+'px';menu.style.top=Math.min(event.clientY,innerHeight-150)+'px';
      for(const [label,name,title]of [['Give projection priority','priority','Display the reprojected surface above the original annotation.'],['Activate quality filter','quality','Show rejected label projections in grey with a black outline, using the saved Labell3D decisions.'],['Show export grid','grid','Paper grid: 5 × 4 tiles, 1216 × 1120 pixels, with the published overlaps.']]){
        const button=document.createElement('button');button.textContent=(this.imageOptions[name]?'✓ ':'')+label;button.title=title;button.setAttribute('role','menuitemcheckbox');button.setAttribute('aria-checked',String(!!this.imageOptions[name]));button.onclick=()=>{this.imageOptions[name]=!this.imageOptions[name];localStorage.setItem(key,JSON.stringify(this.imageOptions));if(name!=='priority')this.loadImageOptions();this.drawV3Evidence();menu.remove();};menu.append(button);
      }
      document.body.append(menu);const close=e=>{if(!menu.contains(e.target)){menu.remove();document.removeEventListener('pointerdown',close,true);}};document.addEventListener('pointerdown',close,true);
    });
    this.stage.addEventListener('pointerdown',event=>{
      if(!(event.ctrlKey||event.metaKey)||event.button!==0)return;event.preventDefault();event.stopImmediatePropagation();
      const rect=this.canvas.getBoundingClientRect(),x=(event.clientX-rect.left)/rect.width*this.canvas.width,y=(event.clientY-rect.top)/rect.height*this.canvas.height;
      const activate=gid=>{const i=aggregation.groundTruth.findIndex(g=>g.id===gid);if(i>=0)selectRegion(i,false);};
      if(this.visibility.showAllLabels){for(const label of this.v3AllLabels?.labels||[])if(containsPolygons(label.polygons,x,y)){activate(label.gt_id);return;}}
      if(this.visibility.showSelectedLabel!==false&&containsPolygons(this.v3Surface?.gt,x,y)){activate(this.slot.gtId);return;}
      for(const a of this.slot.imageOriginalAnnotations){if((this.visibility.showAllLabels||this.visibility.showSelectedLabel!==false&&a.gtId===this.slot.gtId)&&containsRing(a.pixelPoints||a.points.map(([u,v])=>[u*this.canvas.width,v*this.canvas.height]),x,y)){activate(a.gtId);return;}}
      if(this.visibility.showSelectedPrediction!==false&&containsPolygons(this.v3Surface?.prediction,x,y)){activate(this.slot.gtId);return;}
      if(this.visibility.showAllPredictions||this.visibility.showSelectedPrediction!==false){for(const region of this.v3Source?.regions||[])if(containsPolygons(sourcePolygons(region),x,y)){const index=aggregation.observations.findIndex((o,i)=>o.camera_id===this.slot.image.id&&Number(o.producer_id)===Number(region.region_id)&&(!window.BR05_FILTER_RESULT||window.BR05_FILTER_RESULT.observations[i]));if(index>=0){activatePrediction(aggregation.observations[index].group);return;}}}
    },true);
  };

  function installEvidenceV3(){
    if(EvidenceCard.prototype.v3Installed)return;EvidenceCard.prototype.v3Installed=true;
    const original=EvidenceCard.prototype.drawOverlay;
    EvidenceCard.prototype.drawOverlay=function(){
      v3Evidence.add(this);if(!this.canvas.width)return;
      if(!this.v3Initialized){this.v3Initialized=true;this.canvas.style.zIndex='12';if(this.aggregateMask)this.aggregateMask.style.display='none';if(this.gtMask)this.gtMask.style.display='none';if(this.agreementMask)this.agreementMask.style.display='none';
        this.setupV3Evidence();}
      this.drawV3Evidence();
    };
    EvidenceCard.prototype.setupV3Evidence=function(){
      const surface=/^GT-\d+$/.test(this.slot.gtId)&&Boolean(this.slot.gtMaskUrl);this.v3Source=null;this.v3Surface=null;this.v3Revision=0;
      const observer=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){observer.disconnect();this.loadV3Source();if(surface)this.loadV3Surface();}},{rootMargin:'180px'});observer.observe(this.element);
      this.scheduleSurfaceReload=()=>{if(!surface||!this.v3SurfaceStarted)return;clearTimeout(this.v3Timer);this.v3Timer=setTimeout(()=>this.loadV3Surface(),160);};
      const mode=this.element.querySelector('.surface-evidence-mode');if(mode)mode.onchange=()=>{this.surfaceMode=mode.value;this.drawV3Evidence()};
      const controls=this.element.querySelector('.overlay-controls'),modeLabel=mode?.parentElement;
      controls.replaceChildren();
      this.visibility.showSelectedLabel=true;this.visibility.showSelectedPrediction=this.slot.row!=='annotation'&&this.slot.row!=='projection';
      this.visibility.showAllLabels=false;this.visibility.showAllPredictions=false;
      controls.append(this.makeToggle(this.slot.row==='frame'?'Available labels':'Selected label','showSelectedLabel',true,false),this.makeToggle(this.slot.row==='frame'?'Full-frame prediction':'Show prediction','showSelectedPrediction',this.visibility.showSelectedPrediction,false),
        this.makeToggle('Show all labels','showAllLabels',false,false,'All visible 3D GT labels and original annotations in this photograph.'),
        this.makeToggle('Show all predictions','showAllPredictions',false,false,'All native image predictions with the live image size and score filters, including regions without retained 3D support.'));
      if(this.slot.kind==='current_aggregate'){
        controls.querySelectorAll('label')[1].firstChild.nextSibling.textContent=' Show prediction';
        for(const [label,key]of [['True Positive','showTP'],['False Positive','showFP'],['False Negative','showFN']]){
          this.visibility[key]=true;controls.append(this.makeToggle(label,key,true,false));
        }
      }
      this.installImageActions();
      this.v3AllLabels=null;
      const allLabels=controls.querySelectorAll('input')[2];allLabels.dataset.overlay='all-labels';
      controls.querySelectorAll('input')[3].dataset.overlay='all-predictions';
      allLabels.addEventListener('change',()=>{if(allLabels.checked&&!this.v3AllLabels)this.loadV3AllLabels()});
      if(surface||this.slot.selectedAnnotations.length){const focus=document.createElement('button');focus.type='button';focus.className='expand-view';focus.textContent='Fit label';focus.title='Centre the selected GT at up to native 1:1, keeping the full-resolution original';focus.onclick=()=>this.fitV3Label();this.element.querySelector('.image-card-head').append(focus);}
    };
    EvidenceCard.prototype.fitV3Label=function(){let points=[];if(this.v3Surface)points=this.v3Surface.gt.flat(2);else for(const a of this.slot.selectedAnnotations)points.push(...(a.pixelPoints||a.points.map(([x,y])=>[x*this.canvas.width,y*this.canvas.height])));if(!points.length)return;let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;for(const [x,y]of points){x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x);y1=Math.max(y1,y)}const rect=this.stage.getBoundingClientRect(),w=this.slot.image.width,h=this.slot.image.height;const scale=Math.max(1,Math.min(.82*w/Math.max(1,x1-x0),.82*h/Math.max(1,y1-y0),w/(rect.width*(devicePixelRatio||1))));this.zoom={scale,x:rect.width/2-(x0+x1)/2/w*rect.width*scale,y:rect.height/2-(y0+y1)/2/h*rect.height*scale};this.clampZoom();this.applyZoom();};
    EvidenceCard.prototype.loadV3Source=async function(){
      try{const response=await fetch(`/api/v3/regions/${this.slot.image.id}`);if(!response.ok)throw Error(response.status);this.v3Source=await response.json();this.drawV3Evidence();}catch(e){this.stage.title='Native overlay data could not load: '+e.message;}
    };
    EvidenceCard.prototype.loadV3AllLabels=async function(){
      this.stage.dataset.overlayStatus='Loading all labels';
      try{const response=await fetch(`/api/v3/labels/${this.slot.image.id}/polygons.json`);if(!response.ok)throw Error(response.status);this.v3AllLabels=await response.json();delete this.stage.dataset.overlayStatus;this.drawV3Evidence()}catch(e){this.stage.dataset.overlayStatus='All labels error: '+e.message}
    };
    EvidenceCard.prototype.loadV3Surface=async function(){
      this.v3SurfaceStarted=true;const revision=++this.v3Revision;this.stage.dataset.overlayStatus='Updating HQ surface overlay';
      try{const response=await fetch(`/api/v3/surface/${this.slot.gtId}/${this.slot.image.id}/polygons.json?${currentQuery(this.slot.gtId)}`);if(!response.ok)throw Error(response.status);const value=await response.json();if(revision!==this.v3Revision)return;this.v3Surface=value;delete this.stage.dataset.overlayStatus;this.drawV3Evidence();}catch(e){if(revision===this.v3Revision)this.stage.dataset.overlayStatus='Surface overlay error: '+e.message;}
    };
    EvidenceCard.prototype.drawV3Evidence=function(){
      if(!this.canvas.width)return;const context=this.canvas.getContext('2d');context.clearRect(0,0,this.canvas.width,this.canvas.height);
      const source=this.v3Source,surface=this.v3Surface,p=filterMeta?.pixels[Math.floor(filterConfig.state/(filterMeta?.confidence.length||1))]??50,q=filterMeta?.confidence[filterConfig.state%(filterMeta?.confidence.length||1)]??0;
      const strokeWidth=Math.max(.8,1.7*this.canvas.width/Math.max(1,this.stage.getBoundingClientRect().width)/(this.zoom.scale||1));
      const opacity=scene?.overviewOpacity??.75;
      const paint=(polygons,fill,stroke=null,dashed=false)=>{if(!polygons?.length)return;context.save();context.lineWidth=strokeWidth;context.lineJoin='round';context.strokeStyle=stroke||'transparent';context.fillStyle=fill;context.setLineDash(dashed?[strokeWidth*4,strokeWidth*3]:[]);for(const polygon of polygons){context.beginPath();for(const ring of polygon){if(!ring.length)continue;context.moveTo(ring[0][0],ring[0][1]);for(let i=1;i<ring.length;i++)context.lineTo(ring[i][0],ring[i][1]);context.closePath()}context.globalAlpha=opacity;context.fill('evenodd');if(stroke){context.globalAlpha=stroke===v3Palette.gt?1:opacity;if(stroke===v3Palette.gt){context.strokeStyle='rgba(0,0,0,.75)';context.lineWidth=strokeWidth*1.7;context.stroke();context.strokeStyle=stroke;context.lineWidth=strokeWidth;}context.stroke()}}context.restore()};
      const sourcePrediction=this.slot.row==='frame'||this.slot.kind==='current_predictions_frame';
      const labelOn=this.visibility.showSelectedLabel!==false,predictionOn=this.visibility.showSelectedPrediction!==false,allLabels=this.visibility.showAllLabels;
      let annotations=allLabels?this.slot.imageOriginalAnnotations:(labelOn?(this.slot.row==='annotation'?this.slot.selectedAnnotations:this.slot.row==='frame'?this.slot.imageOriginalAnnotations:this.slot.imageOriginalAnnotations.filter(a=>a.gtId===this.slot.gtId)):[]);
      if(this.imageOptions?.priority&&surface)annotations=annotations.filter(a=>a.gtId!==this.slot.gtId);
      const normalized=a=>[[a.pixelPoints||a.points.map(([x,y])=>[x*this.canvas.width,y*this.canvas.height])]];
      const authored=!this.imageOptions?.priority&&annotations.some(a=>(a.classId??0)!==255);
      const allLabelPaths=allLabels&&this.v3AllLabels?this.v3AllLabels.labels.filter(a=>!annotations.some(b=>b.gtId===a.gt_id&&(b.classId??0)!==255)).flatMap(a=>a.polygons):[];
      if(allLabelPaths.length)paint(allLabelPaths,'rgba(240,228,66,.20)',null);
      for(const a of annotations)if((a.classId??0)!==255)paint(normalized(a),'rgba(240,228,66,.20)',null);
      if((this.visibility.showAllPredictions||(sourcePrediction&&predictionOn))&&source){
        let parents=null;
        if(!this.visibility.showAllPredictions&&this.slot.row!=='frame'){
          const selected=aggregation.groundTruth.find(g=>g.id===this.slot.gtId),ids=selected?.analysisPredictionIds||(this.slot.gtId?.startsWith('PRED3D-')?[this.slot.gtId]:[]),groups=new Set(ids.map(id=>Number(id.split('-')[1])-1));parents=new Set();
          for(let i=0;i<aggregation.observations.length;i++){const o=aggregation.observations[i];if(o.camera_id===this.slot.image.id&&groups.has(o.group)&&(this.slot.gtId?.startsWith('PRED3D-')||o.gt_overlap?.[this.slot.gtId]>0)&&(!window.BR05_FILTER_RESULT||window.BR05_FILTER_RESULT.observations[i]))parents.add(Number(o.producer_id));}
        }
        const parts=[];for(const region of source.regions)if(region.area_pixels>=p&&(q===0 || (region.mean_confidence!=null && region.mean_confidence+1e-7>=q))&&(!parents||parents.has(Number(region.region_id))))parts.push(...sourcePolygons(region));paint(parts,'rgba(0,114,178,.30)',v3Palette.prediction);
      }
      if(surface){
        if(labelOn&&!authored&&this.slot.kind!=='current_aggregate')paint(surface.gt,'rgba(240,228,66,.20)',null);
        if(this.slot.kind==='current_aggregate'){
          const clear=paths=>{context.save();context.globalCompositeOperation='destination-out';context.globalAlpha=1;context.fillStyle='#000';for(const polygon of paths||[]){context.beginPath();for(const ring of polygon){ring.forEach(([x,y],i)=>i?context.lineTo(x,y):context.moveTo(x,y));context.closePath();}context.fill('evenodd');}context.restore();};
          if(this.visibility.showFN)clear(surface.fn);
          if(this.visibility.showTP)clear(surface.tp);
          if(predictionOn||this.visibility.showFP)clear(predictionOn&&!this.visibility.showTP?surface.prediction:surface.prediction_without_tp);
          if(this.visibility.showFN)paint(surface.fn,'rgba(213,94,0,.44)',v3Palette.fn);
          if(this.visibility.showTP)paint(surface.tp,'rgba(0,158,115,.44)',v3Palette.tp);
          if(predictionOn||this.visibility.showFP)paint(predictionOn&&!this.visibility.showTP?surface.prediction:surface.prediction_without_tp,'rgba(0,114,178,.38)',v3Palette.prediction);
        }
        else if(predictionOn&&!sourcePrediction&&!this.visibility.showAllPredictions)paint(surface.prediction,'rgba(0,114,178,.30)',v3Palette.prediction);
      }
      // Explicit ignore labels use class 255; binary prediction values of 255
      // remain foreground predictions and are never interpreted as ignores.
      for(const a of annotations)if((a.classId??0)===255)paint(normalized(a),'rgba(128,128,128,.28)','#000000',true);
      if(this.imageOptions?.grid&&this.imageOptionsData){const grid=this.imageOptionsData.grid;context.save();context.font=`${Math.max(18,strokeWidth*8)}px sans-serif`;context.lineWidth=strokeWidth;for(const [i,[x,y]]of grid.origins.entries()){context.strokeStyle='#000';context.setLineDash([]);context.strokeRect(x,y,grid.width,grid.height);context.strokeStyle='#fff';context.setLineDash([strokeWidth*5,strokeWidth*4]);context.strokeRect(x,y,grid.width,grid.height);context.fillStyle='#000';context.fillRect(x+6,y+6,strokeWidth*28,strokeWidth*11);context.fillStyle='#fff';context.fillText(String(i+1),x+10,y+strokeWidth*9);}context.restore();}
      // Yellow outlines are the final draw calls, above all tinted fills.
      if(allLabelPaths.length)paint(allLabelPaths,'rgba(0,0,0,0)',v3Palette.gt);
      if(surface&&labelOn&&!authored)paint(surface.gt,'rgba(0,0,0,0)',v3Palette.gt);
      for(const a of annotations)if((a.classId??0)!==255)paint(normalized(a),'rgba(0,0,0,0)',v3Palette.gt);
      if(this.imageOptions?.quality&&this.imageOptionsData){const ignored=this.visibility.showAllLabels?this.imageOptionsData.ignored:(this.imageOptionsData.quality_labels||[]).filter(row=>row.gt_id===this.slot.gtId).flatMap(row=>row.polygons);paint(ignored,'rgba(136,136,136,.50)','#000000',true);}
    };
    for(const element of document.querySelectorAll('.image-card')){} // Existing cards are registered by the redraw below.
    if(scene)selectRegion(state.regionIndex,false);
  }

  installEvidenceV3();
  initialise().catch(error=>{const panel=$('#scene-error');panel.hidden=false;panel.textContent=error.message;console.error(error);});
})();
