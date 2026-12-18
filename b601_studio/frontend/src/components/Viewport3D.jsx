import { useEffect, useImperativeHandle, useRef, forwardRef } from "react";
import { B601Viewport } from "../scene.js";

const Viewport3D = forwardRef(function Viewport3D({ urdf, telemetry, onIkDrag }, ref) {
  const containerRef = useRef(null);
  const vpRef = useRef(null);
  const onIkDragRef = useRef(onIkDrag);

  useEffect(() => {
    onIkDragRef.current = onIkDrag;
  }, [onIkDrag]);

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
  }));

  return <div ref={containerRef} className="viewport" />;
});

export default Viewport3D;
