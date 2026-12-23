import { defineConfig, devices } from "@playwright/test";

// Port 5199 so it never clashes with a dev server on 5173.
export default defineConfig({
  testDir: "./e2e",
  testMatch: "*.e2e.ts", // keeps vitest (which scans *.test/spec) away from these
  fullyParallel: true,
  reporter: "list",
  use: { baseURL: "http://localhost:5199", trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: "npx vite --port 5199 --strictPort",
    url: "http://localhost:5199",
    env: { VITE_MOCK: "1" },
    reuseExistingServer: false,
  },
});
