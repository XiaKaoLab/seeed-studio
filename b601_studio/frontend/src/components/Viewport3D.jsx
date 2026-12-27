// Studio 3D viewport and camera frame capture.
// Created on 2026-12-25, updated 2026-12-25.
import { useEffect, useImperativeHandle, useRef, useState, forwardRef } from "react";
import { B601Viewport } from "../scene.js";
import { ScanSearch } from "lucide-react";

const Viewport3D = forwardRef(function Viewport3D({ urdf, telemetry, onIkDrag }, ref) {
  const containerRef = useRef(null);
  const vpRef = useRef(null);
  const onIkDragRef = useRef(onIkDrag);
  const tcpRef = useRef({ xyz: [0, 0, 0], rpy: [0, 0, 0] });
  const tcpHistRef = useRef([]);
  const mapModeRef = useRef(false);
  const mapBufRef = useRef({ pos: [], col: [], voxels: new Set(), voxelSize: 0.012, maxPts: 2000000 });
  const [cloudOn, setCloudOn] = useState(true);
  const [mapMode, setMapMode] = useState(false);
  const [viewMode, setViewMode] = useState(() =>
    window.location.pathname === "/mirror" ? "mirror" : "readonly"
  );
  const [cloudPts, setCloudPts] = useState(0);

  useEffect(() => {
    mapModeRef.current = mapMode;
  }, [mapMode]);

  useEffect(() => {
    onIkDragRef.current = onIkDrag;
  }, [onIkDrag]);

  useEffect(() => {
    if (telemetry?.tcp?.xyz?.length >= 3) {
      tcpRef.current = {
        xyz: telemetry.tcp.xyz,
        rpy: telemetry.tcp.rpy?.length >= 3 ? telemetry.tcp.rpy : [0, 0, 0],
      };
    }
  }, [telemetry]);

  useEffect(() => {
    if (!containerRef.current) return undefined;
    const vp = new B601Viewport(containerRef.current, {
      onIkDrag: (xyz) => onIkDragRef.current?.(xyz),
    });
    vpRef.current = vp;
    return () => {
      vp.dispose();
      vpRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!cloudOn) {
      vpRef.current?.clearCameraPointCloud();
      setCloudPts(0);
      return undefined;
    }
    let alive = true;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    let busy = false;
    const ws = new WebSocket(`ws://${window.location.host}/stream?compact=true&stride=4`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = async (ev) => {
      if (!alive || !(ev.data instanceof ArrayBuffer)) return;
      let tick = null;
      try {
        const dv = new DataView(ev.data);
        const hlen = dv.getUint32(0, true);
        const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(ev.data, 4, hlen)));
        tick = meta.tick;
        ws.send(String(tick));
        if (busy || meta.format !== "z14l2" || !meta.k || meta.k.length < 4) return;
        busy = true;
        const rgbOff = 4 + hlen;
        const depthOff = rgbOff + meta.rgb + meta.heat;
        const stride = meta.stride || 4;
        const w = Math.floor(848 / stride);
        const h = Math.floor(480 / stride);
        const depthBytes = new Uint8Array(ev.data, depthOff, w * h * 2);
        const depthDv = new DataView(depthBytes.buffer, depthBytes.byteOffset, depthBytes.byteLength);

        const blob = new Blob([new Uint8Array(ev.data, rgbOff, meta.rgb)], { type: "image/jpeg" });
        const bmp = await createImageBitmap(blob);
        if (!alive) {
          bmp.close();
          return;
        }
        canvas.width = w;
        canvas.height = h;
        ctx.drawImage(bmp, 0, 0, w, h);
        bmp.close();
        const imgData = ctx.getImageData(0, 0, w, h).data;

        const [fx, fy, cx, cy] = meta.k;
        const { xyz: tcp, rpy } = tcpRef.current || { xyz: [0, 0, 0], rpy: [0, 0, 0] };
        // Calibrated eye-in-hand transform: tool_from_camera_mm (Park method, official D415 K).
        const cr = Math.cos(rpy[0]), sr = Math.sin(rpy[0]);
        const cp = Math.cos(rpy[1]), sp = Math.sin(rpy[1]);
        const cyw = Math.cos(rpy[2]), syw = Math.sin(rpy[2]);
        // R_bt = Rz(yaw) * Ry(pitch) * Rx(roll)
        const r00 = cyw * cp, r01 = cyw * sp * sr - syw * cr, r02 = cyw * sp * cr + syw * sr;
        const r10 = syw * cp, r11 = syw * sp * sr + cyw * cr, r12 = syw * sp * cr - cyw * sr;
        const r20 = -sp,      r21 = cp * sr,                  r22 = cp * cr;
        // T_tc (mm)
        const tx = 110.2203, ty = -32.1381, tz = -145.7830;
        const c00 = -0.0878, c01 = -0.8341, c02 = -0.5447;
        const c10 =  0.9959, c11 = -0.0612, c12 = -0.0669;
        const c20 =  0.0225, c21 = -0.5483, c22 =  0.8360;

        const pos = new Float32Array(w * h * 3);
        const col = new Float32Array(w * h * 3);
        let n = 0;
        for (let row = 0; row < h; row++) {
          const v = row * stride;
          for (let colIdx = 0; colIdx < w; colIdx++) {
            const idx = row * w + colIdx;
            const raw = depthDv.getUint16(idx * 2, true);
            const zMm = raw & 0x3fff;
            if (zMm < 80 || zMm > 2200) continue;
            const u = colIdx * stride;
            const xc = ((u - cx) * zMm) / fx;
            const yc = ((v - cy) * zMm) / fy;
            // Camera -> Tool (mm)
            const px = c00 * xc + c01 * yc + c02 * zMm + tx;
            const py = c10 * xc + c11 * yc + c12 * zMm + ty;
            const pz = c20 * xc + c21 * yc + c22 * zMm + tz;
            // Tool -> Base (m, robot Z-up)
            const bx = tcp[0] + (r00 * px + r01 * py + r02 * pz) / 1000;
            const by = tcp[1] + (r10 * px + r11 * py + r12 * pz) / 1000;
            const bz = tcp[2] + (r20 * px + r21 * py + r22 * pz) / 1000;
            // Robot Z-up -> Three.js Y-up
            pos[n * 3] = bx;
            pos[n * 3 + 1] = bz;
            pos[n * 3 + 2] = -by;
            col[n * 3] = imgData[idx * 4] / 255;
            col[n * 3 + 1] = imgData[idx * 4 + 1] / 255;
            col[n * 3 + 2] = imgData[idx * 4 + 2] / 255;
            n++;
          }
        }
        if (n > 0) {
          if (mapModeRef.current) {
            const buf = mapBufRef.current;
            const vs = buf.voxelSize;
            const step = 4;
            let added = 0;
            for (let i = 0; i < n; i += step) {
              if (buf.pos.length / 3 >= buf.maxPts) break;
              const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
              const key = `${Math.round(x / vs)},${Math.round(y / vs)},${Math.round(z / vs)}`;
              if (buf.voxels.has(key)) continue;
              buf.voxels.add(key);
              buf.pos.push(x, y, z);
              buf.col.push(col[i * 3], col[i * 3 + 1], col[i * 3 + 2]);
              added++;
            }
            if (added > 0) {
              vpRef.current?.setCameraPointCloud(new Float32Array(buf.pos), new Float32Array(buf.col));
              setCloudPts(Math.floor(buf.pos.length / 3));
            }
          } else {
            vpRef.current?.setCameraPointCloud(pos.subarray(0, n * 3), col.subarray(0, n * 3));
            setCloudPts(n);
          }
        }
      } catch {
        if (tick !== null) {
          try { ws.send(String(tick)); } catch {}
        }
      } finally {
        busy = false;
      }
    };
    return () => {
      alive = false;
      ws.close();
    };
  }, [cloudOn]);

  useEffect(() => {
    if (urdf && vpRef.current) {
      vpRef.current.loadUrdfScene(urdf);
    }
  }, [urdf]);

  useEffect(() => {
    if (telemetry && vpRef.current) {
      vpRef.current.updateFromTelemetry(telemetry);
    }
  }, [telemetry]);

  useImperativeHandle(ref, () => ({
    resetCamera: () => vpRef.current?.resetCamera(),
    snapshot: (maxSide) => {
      const view = vpRef.current;
      if (!view) throw new Error("仿真视图尚未就绪");
      view.renderer.render(view.scene, view.camera);
      const canvas = view.renderer.domElement;
      const scale = maxSide / Math.max(canvas.width, canvas.height);
      if (scale < 1) {
        const small = document.createElement("canvas");
        small.width = Math.max(1, Math.round(canvas.width * scale));
        small.height = Math.max(1, Math.round(canvas.height * scale));
        small.getContext("2d").drawImage(canvas, 0, 0, small.width, small.height);
        return small.toDataURL("image/jpeg", 0.85);
      }
      return canvas.toDataURL("image/jpeg", 0.88);
    },
  }));

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      <div ref={containerRef} className="viewport" />
      <div
        style={{
          position: "absolute",
          left: 16,
          top: "50%",
          transform: "translateY(-50%)",
          display: "inline-flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 4,
          padding: 6,
          borderRadius: 999,
          border: "1px solid rgba(20, 32, 31, 0.12)",
          background: "rgba(255, 255, 255, 0.88)",
          backdropFilter: "blur(12px)",
          boxShadow: "0 4px 16px rgba(20, 32, 31, 0.1)",
          zIndex: 5,
        }}
      >
        <button
          type="button"
          title={cloudOn ? `D415 点云：开（${cloudPts.toLocaleString()} 点）` : "D415 点云：关"}
          onClick={() => setCloudOn((v) => !v)}
          style={{
            width: 34,
            height: 34,
            display: "grid",
            placeItems: "center",
            borderRadius: 999,
            border: "none",
            background: cloudOn ? "#14201f" : "transparent",
            color: cloudOn ? "#36e6cd" : "#3a4947",
            cursor: "pointer",
          }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z" />
          </svg>
        </button>
        <button
          type="button"
          title={mapMode ? "建图累积：开" : "建图累积：关"}
          onClick={() => setMapMode((v) => !v)}
          style={{
            width: 34,
            height: 34,
            display: "grid",
            placeItems: "center",
            borderRadius: 999,
            border: "none",
            background: mapMode ? "#0d9488" : "transparent",
            color: mapMode ? "#ffffff" : "#3a4947",
            cursor: "pointer",
          }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <polygon points="12 2 2 7 12 12 22 7 12 2" />
            <polyline points="2 17 12 22 22 17" />
            <polyline points="2 12 12 17 22 12" />
          </svg>
        </button>
        {mapMode && (
          <button
            type="button"
            title="清空地图"
            onClick={() => {
              mapBufRef.current.pos = [];
              mapBufRef.current.col = [];
              mapBufRef.current.voxels.clear();
              vpRef.current?.clearCameraPointCloud();
              setCloudPts(0);
            }}
            style={{
              width: 34,
              height: 34,
              display: "grid",
              placeItems: "center",
              borderRadius: 999,
              border: "none",
              background: "rgba(220, 38, 38, 0.1)",
              color: "#b91c1c",
              cursor: "pointer",
            }}
          >
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="3 6 5 6 21 6" />
              <path d="M19 6l-1 14H6L5 6" />
              <path d="M10 11v6M14 11v6" />
            </svg>
          </button>
        )}
        <span style={{ height: 1, width: 18, background: "rgba(20, 32, 31, 0.14)", margin: "2px 0" }} />
        <button
          type="button"
          title="只读模式"
          onClick={() => {
            setViewMode("readonly");
            if (window.location.pathname !== "/") {
              window.location.assign("/");
            }
          }}
          style={{
            width: 34,
            height: 34,
            display: "grid",
            placeItems: "center",
            borderRadius: 999,
            border: "none",
            background: viewMode === "readonly" ? "#14201f" : "transparent",
            color: viewMode === "readonly" ? "#f5f7f6" : "#3a4947",
            cursor: "pointer",
          }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" />
            <circle cx="12" cy="12" r="3" />
          </svg>
        </button>
        <button
          type="button"
          title="镜像模式"
          onClick={() => {
            setViewMode("mirror");
            if (window.location.pathname !== "/mirror") {
              window.location.assign("/mirror");
            }
          }}
          style={{
            width: 34,
            height: 34,
            display: "grid",
            placeItems: "center",
            borderRadius: 999,
            border: "none",
            background: viewMode === "mirror" ? "#14201f" : "transparent",
            color: viewMode === "mirror" ? "#f5f7f6" : "#3a4947",
            cursor: "pointer",
          }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M8 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h3" />
            <path d="M16 3h3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-3" />
            <line x1="12" y1="2" x2="12" y2="22" strokeDasharray="3 3" />
          </svg>
        </button>
        {telemetry?.bus?.virtual && viewMode !== "mirror" && (
          <button
            type="button"
            title="聚焦夹爪（R 恢复视角）"
            aria-label="聚焦夹爪"
            onClick={() => vpRef.current?.focusGripper()}
            style={{width:34,height:34,display:"grid",placeItems:"center",borderRadius:999,
              border:"none",background:"transparent",color:"#3a4947",cursor:"pointer"}}
          >
            <ScanSearch size={18}/>
          </button>
        )}
        <a
          href="/d415"
          target="_blank"
          rel="noreferrer"
          title="打开四维感知页面 (/d415)"
          style={{
            width: 34,
            height: 34,
            display: "grid",
            placeItems: "center",
            borderRadius: 999,
            color: "#3a4947",
            textDecoration: "none",
          }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
            <circle cx="12" cy="13" r="4" />
          </svg>
        </a>
      </div>
    </div>
  );
});

export default Viewport3D;
