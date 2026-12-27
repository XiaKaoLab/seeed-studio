/**
 * Created on 2026-12-18, updated 2026-12-25
 * @author: https://github.com/Linmoqian
 * Precision 3D Studio Viewport for Seeed Studio reBot Arm B601-RS.
 * Renders the authentic multi-material URDF hierarchy & official STL meshes,
 * interactive 3D TransformControls gizmo (IK / Impedance), and subtle Z-fence shield.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

const FINGER_MAX_M = 0.05;

// ContactScene.finger0/1 are 32 × 8 × 30 mm, on the -Y/+Y sides of the TCP.
// The stock STL ends 18.79 mm behind that centre. A simulation-only shoe
// connects each tapered tip to its pad without moving the free cube.
function contactShoe(sign) {
  const shoe = new THREE.Group();
  shoe.rotation.z = sign < 0 ? Math.PI : 0;
  const rubber = new THREE.MeshStandardMaterial({ color: 0x24282a, roughness: 0.86 });
  const carrier = new THREE.MeshStandardMaterial({ color: 0x475052, metalness: 0.48, roughness: 0.45 });
  const steel = new THREE.MeshStandardMaterial({ color: 0xa9b1af, metalness: 0.75, roughness: 0.38 });
  function part(geometry, material, x, y, z) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    shoe.add(mesh);
    return mesh;
  }
  part(new RoundedBoxGeometry(.032, .003, .030, 2, .0006), rubber, 0, .0015, 0);
  part(new RoundedBoxGeometry(.031, .005, .029, 2, .001), carrier, 0, .0055, 0);
  part(new RoundedBoxGeometry(.012, .008, .027, 2, .0015), carrier, 0, .006, -.022);
  for (const x of [-.0095, .0095]) {
    part(new THREE.CylinderGeometry(.002, .002, .0006, 16), steel, x, .008, 0);
    part(new THREE.CylinderGeometry(.001, .001, .0003, 6), rubber, x, .0083, 0);
  }
  return shoe;
}

function applyUrdfOrigin(obj, xyz, rpy) {
  obj.position.set(xyz[0], xyz[1], xyz[2]);
  const euler = new THREE.Euler(rpy[0], rpy[1], rpy[2], "ZYX");
  obj.quaternion.setFromEuler(euler);
}

function createMaterial(name, rgba) {
  const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
  if (name === "rs_anodized_silver") {
    return new THREE.MeshStandardMaterial({
      color,
      metalness: 0.72,
      roughness: 0.30,
    });
  }
  if (name === "rs_seeed_green") {
    return new THREE.MeshStandardMaterial({
      color,
      metalness: 0.12,
      roughness: 0.42,
    });
  }
  if (name === "rs_motor_black" || name === "rs_base_black") {
    return new THREE.MeshStandardMaterial({
      color: color.clone().offsetHSL(0, 0, 0.05),
      metalness: 0.52,
      roughness: 0.40,
    });
  }
  return new THREE.MeshStandardMaterial({
    color: color.clone().offsetHSL(0, 0, 0.04),
    metalness: 0.14,
    roughness: 0.68,
  });
}

export class B601Viewport {
  constructor(container, { onIkDrag } = {}) {
    this.container = container;
    this.onIkDrag = onIkDrag;
    this.jointNodes = new Map();
    this.isDraggingGizmo = false;
    this.ikModeActive = false;

    // Scene & Studio Cyclorama Environment
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#F3F4F1");
    this.scene.fog = new THREE.Fog("#F3F4F1", 2.4, 5.4);

    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;

    this.camera = new THREE.PerspectiveCamera(35, w / h, 0.02, 20);
    this.defaultCamPos = new THREE.Vector3(0.90, 0.72, 1.36);
    this.defaultTarget = new THREE.Vector3(0.32, 0.28, 0.0);
    this.camera.position.copy(this.defaultCamPos);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setSize(w, h);
    const gl = this.renderer.getContext();
    const debug = gl.getExtension("WEBGL_debug_renderer_info");
    const device = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : "";
    this.software = /swiftshader|llvmpipe|software rasterizer/i.test(device);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, this.software ? 0.75 : 2));
    this.renderer.shadowMap.enabled = !this.software;
    this.needsFrame = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    container.appendChild(this.renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    // Soft daylight laboratory lighting
    const hemi = new THREE.HemisphereLight(0xffffff, 0xd8dcd4, 0.75);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfffef8, 1.45);
    keyLight.position.set(1.6, 2.8, 1.8);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.2;
    keyLight.shadow.camera.far = 7;
    keyLight.shadow.camera.left = -1.2;
    keyLight.shadow.camera.right = 1.2;
    keyLight.shadow.camera.top = 1.2;
    keyLight.shadow.camera.bottom = -1.2;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.radius = 3;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xeef5ff, 0.55);
    rimLight.position.set(-1.8, 1.4, -1.5);
    this.scene.add(rimLight);

    this._buildStudioFloor();

    // OrbitControls
    this.orbit = new OrbitControls(this.camera, this.renderer.domElement);
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = 0.07;
    this.orbit.target.copy(this.defaultTarget);
    this.orbit.minDistance = 0.35;
    this.orbit.maxDistance = 3.2;
    this.orbit.maxPolarAngle = Math.PI * 0.495;
    this.orbit.update();

    // Robot Z-up root container (URDF Z-up -> Three.js Y-up)
    this.robotRoot = new THREE.Group();
    this.robotRoot.rotation.x = -Math.PI / 2;
    this.scene.add(this.robotRoot);

    this._buildTcpIndicators();
    this._buildIkGizmo();
    this._buildPbvsObjects();

    this._onResizeBound = () => this._onResize();
    window.addEventListener("resize", this._onResizeBound);
    this._rafId = 0;
    this._disposed = false;
    this._animate();
  }

  _buildPbvsObjects() {
    const cubeGeo = new RoundedBoxGeometry(0.042, 0.042, 0.042, 2, 0.0008);
    const cubeMat = new THREE.MeshStandardMaterial({
      color: 0xe85d2a,
      roughness: 0.35,
      metalness: 0.12,
    });
    this.pbvsCube = new THREE.Mesh(cubeGeo, cubeMat);
    this.pbvsCube.castShadow = true;
    this.pbvsCube.receiveShadow = true;
    this.pbvsCube.position.set(0.34, -0.10, 0.055);
    this.robotRoot.add(this.pbvsCube);

    // Ambient contact shadow also works on software WebGL without shadow maps.
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: { lift: { value: 0 } },
      vertexShader: `varying vec2 p;
        void main(){p=uv-.5; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec2 p; uniform float lift;
        void main(){
          vec2 d=max(abs(p)-vec2(.19*(1.-lift)),0.);
          float a=exp(-dot(d,d)*mix(68.,16.,lift));
          gl_FragColor=vec4(.04,.055,.04,a*mix(.34,.045,lift));
        }`,
    }));
    shadow.visible = false;
    this.contactShadow = shadow;
    this.robotRoot.add(shadow);

    const ringGeo = new THREE.RingGeometry(0.028, 0.038, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x4c7816,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65,
    });
    this.pbvsPlaceRing = new THREE.Mesh(ringGeo, ringMat);
    this.pbvsPlaceRing.position.set(0.24, 0.18, 0.002);
    this.robotRoot.add(this.pbvsPlaceRing);
    this.contactTable = new THREE.Mesh(
      new THREE.BoxGeometry(0.42, 0.76, 0.034),
      new THREE.MeshStandardMaterial({ color: 0xd7ded4, roughness: 0.85 })
    );
    this.contactTable.position.set(0.32, 0, 0.017);
    this.contactTable.receiveShadow = true;
    this.contactTable.visible = false;
    this.robotRoot.add(this.contactTable);
  }

  _buildStudioFloor() {
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 8),
      new THREE.ShadowMaterial({ opacity: 0.11 })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.receiveShadow = true;
    this.scene.add(shadowPlane);

    const grid = new THREE.GridHelper(3.2, 32, 0xd4d8cf, 0xe6e9e2);
    grid.position.y = 0.0005;
    if (Array.isArray(grid.material)) {
      grid.material.forEach((m) => {
        m.transparent = true;
        m.opacity = 0.65;
      });
    } else {
      grid.material.transparent = true;
      grid.material.opacity = 0.65;
    }
    this.scene.add(grid);

    [
      { radius: 0.35, opacity: 0.38 },
      { radius: 0.7, opacity: 0.65 },
    ].forEach(({ radius, opacity }) => {
      const ringPts = [];
      for (let i = 0; i <= 128; i++) {
        const a = (i / 128) * Math.PI * 2;
        ringPts.push(new THREE.Vector3(Math.cos(a) * radius, 0.001, Math.sin(a) * radius));
      }
      const ringGeo = new THREE.BufferGeometry().setFromPoints(ringPts);
      const ring = new THREE.Line(
        ringGeo,
        new THREE.LineBasicMaterial({ color: 0xc1c8bc, transparent: true, opacity })
      );
      this.scene.add(ring);
    });

    // Subtle translucent Z-Fence safety plane indicator
    this.zFenceMesh = new THREE.Mesh(
      new THREE.CircleGeometry(0.7, 72),
      new THREE.MeshBasicMaterial({
        color: 0x4c7816,
        transparent: true,
        opacity: 0.04,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    this.zFenceMesh.rotation.x = -Math.PI / 2;
    this.zFenceMesh.position.y = 0.04;
    this.scene.add(this.zFenceMesh);
  }

  _buildTcpIndicators() {
    this.tcpMarker = new THREE.Group();
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.008, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x4c7816 })
    );
    this.tcpMarker.add(sphere);
    const axes = new THREE.AxesHelper(0.065);
    this.tcpMarker.add(axes);
    this.robotRoot.add(this.tcpMarker);

    this.trailPoints = [];
    this.maxTrail = 90;
    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({
      color: 0x6c9c24,
      transparent: true,
      opacity: 0.55,
    });
    this.trailLine = new THREE.Line(trailGeo, trailMat);
    this.robotRoot.add(this.trailLine);
  }

  _buildIkGizmo() {
    this.ikHandle = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 24, 24),
      new THREE.MeshStandardMaterial({
        color: 0xb9d51e,
        emissive: 0x4c7816,
        emissiveIntensity: 0.25,
        transparent: true,
        opacity: 0.82,
        roughness: 0.25,
      })
    );
    this.ikHandle.visible = false;
    this.scene.add(this.ikHandle);

    this.transform = new TransformControls(this.camera, this.renderer.domElement);
    this.invalidate = () => { this.needsFrame = true; };
    this.orbit.addEventListener("change", this.invalidate);
    this.transform.addEventListener("change", this.invalidate);
    this.transform.setMode("translate");
    this.transform.setSize(0.62);
    this.transform.detach();
    this.transform.enabled = false;
    this.scene.add(this.transform.getHelper());

    this.transform.addEventListener("dragging-changed", (ev) => {
      this.orbit.enabled = !ev.value;
      this.isDraggingGizmo = ev.value;
    });

    let lastSent = 0;
    this.transform.addEventListener("objectChange", () => {
      if (!this.isDraggingGizmo || !this.ikModeActive) return;
      const now = performance.now();
      if (now - lastSent < 33) return;
      lastSent = now;
      const p = this.ikHandle.position;
      const urdfXyz = [p.x, -p.z, Math.max(0.03, p.y)];
      this.onIkDrag?.(urdfXyz);
    });
  }

  async loadUrdfScene(urdfData) {
    const loader = new STLLoader();
    const linkGroups = new Map();

    for (const [lname, ldef] of Object.entries(urdfData.links)) {
      const grp = new THREE.Group();
      grp.name = lname;
      linkGroups.set(lname, grp);

      for (const vis of ldef.visuals) {
        const holder = new THREE.Group();
        applyUrdfOrigin(holder, vis.origin_xyz, vis.origin_rpy);
        grp.add(holder);

        loader.load(
          vis.mesh_url,
          (geometry) => {
            geometry.computeVertexNormals();
            const mat = createMaterial(vis.material, vis.rgba);
            const mesh = new THREE.Mesh(geometry, mat);
            mesh.castShadow = true;
            mesh.receiveShadow = true;
            holder.add(mesh);
            this.needsFrame = true;
          },
          undefined,
          (err) => console.warn("Failed loading STL:", vis.mesh_url, err)
        );
      }
    }

    const wrist = linkGroups.get("link6");
    if (wrist) {
      this.contactShoes = [-1, 1].map(sign => {
        const shoe = contactShoe(sign);
        shoe.visible = false;
        wrist.add(shoe);
        return shoe;
      });
    }
    const rootGroup = linkGroups.get(urdfData.root_link);
    if (rootGroup) {
      this.robotRoot.add(rootGroup);
    }

    for (const j of urdfData.joints) {
      const parentGroup = linkGroups.get(j.parent);
      const childGroup = linkGroups.get(j.child);
      if (!parentGroup || !childGroup) continue;

      const originNode = new THREE.Group();
      originNode.name = `${j.name}_origin`;
      applyUrdfOrigin(originNode, j.origin_xyz, j.origin_rpy);
      parentGroup.add(originNode);

      const motionNode = new THREE.Group();
      motionNode.name = j.name;
      originNode.add(motionNode);
      motionNode.add(childGroup);

      this.jointNodes.set(j.name, {
        node: motionNode,
        type: j.type,
        axis: new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize(),
      });
    }
  }

  updateFromTelemetry(state) {
    if (!state?.joints) return;
    const mirror = state.mode === "MIRROR";
    const contact = !mirror && state.bus?.virtual && state.pbvs?.contact;
    this.pbvsCube.visible = this.pbvsPlaceRing.visible = !mirror;
    this.contactTable.visible = this.contactShadow.visible = !!contact;
    this.tcpMarker.visible = this.trailLine.visible = !mirror && (!contact || state.mode === "CARTESIAN_IK" || state.mode === "IMPEDANCE");
    // Only visual changes need a draw. CAN counters and timing fields update independently.
    const overlay = [
      state.mode, state.pbvs?.object_xyz_m, state.pbvs?.place_xyz_m,
      state.pbvs?.contact?.quaternion_wxyz, state.pbvs?.contact?.pad_travel_m,
      state.tcp?.target_xyz, state.impedance?.target_xyz, state.safety?.z_fence_enabled,
      state.safety?.table_z_min_mm, state.safety?.z_fence_active,
    ].join("|");
    // Suppress subpixel encoder chatter on CPU renderers. Compare against the
    // last requested pose so a sequence of small movements still accumulates.
    const tolerance = this.software ? 0.001 : 0;
    if (overlay !== this.lastOverlay || !this.lastAngles ||
        state.joints.some((j, i) => Math.abs(j.q_actual - this.lastAngles[i]) > tolerance)) {
      this.needsFrame = true;
      this.lastAngles = state.joints.map(j => j.q_actual);
      this.lastOverlay = overlay;
    }
    for (let i = 0; i < 6; i++) {
      const jState = state.joints[i];
      const entry = this.jointNodes.get(jState.name);
      if (entry && entry.type === "revolute") {
        entry.node.quaternion.setFromAxisAngle(entry.axis, jState.q_actual);
      }
    }

    const gripNorm = state.joints[6]?.q_actual ?? 0.5;
    const travel = Math.max(0, Math.min(1, gripNorm)) * FINGER_MAX_M;
    for (const [index, gName] of ["gripper_joint2", "gripper_joint1"].entries()) {
      const entry = this.jointNodes.get(gName);
      const gap = contact?.pad_travel_m?.[index] ?? travel;
      if (entry && entry.type === "prismatic") {
        entry.node.position.copy(entry.axis).multiplyScalar(gap);
      }
      const shoe = this.contactShoes?.[index];
      if (shoe) {
        shoe.visible = !!contact;
        shoe.position.set(0, index ? gap : -gap, .185);
      }
    }

    if (state.tcp?.xyz) {
      const [x, y, z] = state.tcp.xyz;
      this.tcpMarker.position.set(x, y, z);
      if (state.tcp.rpy) {
        const [r, p, yw] = state.tcp.rpy;
        this.tcpMarker.quaternion.setFromEuler(new THREE.Euler(r, p, yw, "ZYX"));
      }
      const last = this.trailPoints[this.trailPoints.length - 1];
      const cur = new THREE.Vector3(x, y, z);
      if (!last || last.distanceTo(cur) > 0.004) {
        this.trailPoints.push(cur);
        if (this.trailPoints.length > this.maxTrail) {
          this.trailPoints.shift();
        }
        this.trailLine.geometry.setFromPoints(this.trailPoints);
      }
    }

    if (state.pbvs?.object_xyz_m && this.pbvsCube) {
      const [ox, oy, oz] = state.pbvs.object_xyz_m;
      this.pbvsCube.position.set(ox, oy, oz);
      const [w, x, y, z] = state.pbvs.contact?.quaternion_wxyz ?? [1, 0, 0, 0];
      this.pbvsCube.quaternion.set(x, y, z, w);
      if (contact) {
        const lift = THREE.MathUtils.clamp((oz - .055) / .085, 0, 1);
        this.contactShadow.position.set(ox, oy, .0341);
        this.contactShadow.scale.setScalar(.088 + lift * .08);
        this.contactShadow.material.uniforms.lift.value = lift;
      }
    }
    if (state.pbvs?.place_xyz_m && this.pbvsPlaceRing) {
      const [px, py] = state.pbvs.place_xyz_m;
      this.pbvsPlaceRing.position.set(px, py, state.pbvs.contact ? 0.035 : 0.002);
    }

    const wantGizmo = state.mode === "CARTESIAN_IK" || state.mode === "IMPEDANCE";
    if (wantGizmo !== this.ikModeActive) {
      this.ikModeActive = wantGizmo;
      this.ikHandle.visible = wantGizmo;
      if (wantGizmo) this.transform.attach(this.ikHandle);
      else this.transform.detach();
      this.transform.enabled = wantGizmo;
    }
    const targetSrc =
      state.mode === "IMPEDANCE" ? state.impedance?.target_xyz : state.tcp?.target_xyz;
    if (wantGizmo && !this.isDraggingGizmo && targetSrc) {
      const [tx, ty, tz] = targetSrc;
      this.ikHandle.position.set(tx, tz, -ty);
    }

    if (this.zFenceMesh && state.safety) {
      this.zFenceMesh.visible = !mirror && Boolean(state.safety.z_fence_enabled);
      this.zFenceMesh.position.y = (state.safety.table_z_min_mm ?? 40) / 1000;
      const hit = Boolean(state.safety.z_fence_active);
      this.zFenceMesh.material.color.setHex(hit ? 0xc8372d : 0x4c7816);
      this.zFenceMesh.material.opacity = hit ? 0.16 : 0.04;
    }
  }

  focusGripper() {
    const tip = this.tcpMarker.getWorldPosition(new THREE.Vector3());
    this.orbit.target.copy(tip).add(new THREE.Vector3(0, .03, -.035));
    this.camera.position.copy(this.orbit.target).add(new THREE.Vector3(.35, .09, .115));
    this.orbit.update();
    this.needsFrame = true;
  }

  resetCamera() {
    this.camera.position.copy(this.defaultCamPos);
    this.orbit.target.copy(this.defaultTarget);
    this.orbit.update();
  }

  _onResize() {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.needsFrame = true;
  }

  _animate() {
    if (this._disposed) return;
    this._rafId = requestAnimationFrame(() => this._animate());
    this.orbit.update();
    if (!this.needsFrame) return;
    if (this.software) {
      const now = performance.now();
      if (now - (this.lastDrawMs ?? 0) < 1000 / 15) return;
      this.lastDrawMs = now;
    }
    this.needsFrame = false;
    this.renderer.render(this.scene, this.camera);
  }

  setCameraPointCloud(positions, colors) {
    if (!this.cameraCloud) {
      const geo = new THREE.BufferGeometry();
      const mat = new THREE.PointsMaterial({ size: 0.009, vertexColors: true, sizeAttenuation: true });
      this.cameraCloud = new THREE.Points(geo, mat);
      this.scene.add(this.cameraCloud);
    }
    const geo = this.cameraCloud.geometry;
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeBoundingSphere();
    this.cameraCloud.visible = true;
    this.needsFrame = true;
  }

  clearCameraPointCloud() {
    if (this.cameraCloud) {
      this.cameraCloud.visible = false;
      this.needsFrame = true;
    }
  }

  dispose() {
    this._disposed = true;
    cancelAnimationFrame(this._rafId);
    window.removeEventListener("resize", this._onResizeBound);
    this.orbit.removeEventListener("change", this.invalidate);
    this.transform.removeEventListener("change", this.invalidate);
    this.orbit.dispose();
    this.transform.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
