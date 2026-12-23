import { describe, expect, it, vi } from "vitest";
import { initialTheme, toggleTheme } from "./theme";

describe("theme preference", () => {
  it("uses a saved choice before the OS preference", () => {
    expect(initialTheme({ getItem: () => "light" }, true)).toBe("light");
    expect(initialTheme({ getItem: () => "dark" }, false)).toBe("dark");
  });
  it("follows the OS when storage is empty, invalid or unavailable", () => {
    expect(initialTheme({ getItem: () => null }, true)).toBe("dark");
    expect(initialTheme({ getItem: () => "invalid" }, false)).toBe("light");
    expect(initialTheme({ getItem: () => { throw new Error("unavailable"); } }, true)).toBe("dark");
  });
  it("toggles and persists the choice", () => {
    const setItem = vi.fn();
    expect(toggleTheme("light", { setItem })).toBe("dark");
    expect(setItem).toHaveBeenCalledWith("theme", "dark");
    expect(toggleTheme("dark", { setItem })).toBe("light");
    expect(setItem).toHaveBeenLastCalledWith("theme", "light");
  });
  it("still toggles when storage is unavailable", () => {
    expect(toggleTheme("light", { setItem: () => { throw new Error("unavailable"); } })).toBe("dark");
  });
});
