// Select the isolated telemetry view without mounting controller shortcuts.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
import { StrictMode } from "react";
import Mirror from "./components/Mirror.jsx";
import { createRoot } from "react-dom/client";
import "./styles.css";
import App from "./App.jsx";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    {location.pathname === "/mirror" ? <Mirror /> : <App />}
  </StrictMode>
);
