import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import { applyTheme, initialTheme } from "./theme";

applyTheme(initialTheme(window.localStorage, window.matchMedia("(prefers-color-scheme: dark)").matches));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
