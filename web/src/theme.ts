export type Theme = "light" | "dark";
const KEY = "theme";

export function initialTheme(storage: Pick<Storage, "getItem">, prefersDark: boolean): Theme {
  try {
    const saved = storage.getItem(KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch { /* Storage can be unavailable in private browsing. */ }
  return prefersDark ? "dark" : "light";
}

export function toggleTheme(current: Theme, storage: Pick<Storage, "setItem">): Theme {
  const next = current === "dark" ? "light" : "dark";
  try { storage.setItem(KEY, next); } catch { /* Keep the choice for this session. */ }
  return next;
}

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle("dark", theme === "dark");
}
