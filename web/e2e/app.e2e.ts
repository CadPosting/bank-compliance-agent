import { expect, test, type Page } from "@playwright/test";

async function ask(page: Page, text: string) {
  await page.getByRole("textbox").fill(text);
  await page.getByRole("button", { name: "Send" }).click();
}

test.beforeEach(async ({ page }) => {
  await page.goto("/");
});

test("question -> progress -> answer with citation chip -> passage popover", async ({ page }) => {
  await ask(page, "What does KVKK say about consent?");
  await expect(page.getByText(/Working on it|Checking the question|Searching the documents/)).toBeVisible();
  const chip = page.getByRole("button", { name: "kvkk-6698-en p.4" });
  await expect(chip).toBeVisible();
  await chip.click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("Mock passage");
  const link = dialog.getByRole("link", { name: "Open source" });
  await expect(link).toHaveAttribute("href", "https://www.kvkk.gov.tr/");
  await expect(link).toHaveAttribute("target", "_blank");
  await expect(link).toHaveAttribute("rel", /noopener/);
  await expect(link).toHaveAttribute("rel", /noreferrer/);
  await dialog.getByRole("button", { name: "Close" }).click();
  await expect(dialog).toBeHidden();
});

test("approval: approve", async ({ page }) => {
  await ask(page, "Please email the DPO");
  await expect(page.getByText("Draft email, needs your approval")).toBeVisible();
  await page.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(page.getByText("Approved.", { exact: true })).toBeVisible();
  await expect(page.getByText("Mock: draft approved.")).toBeVisible();
});

test("approval: edit", async ({ page }) => {
  await ask(page, "Please email the DPO");
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await page.getByRole("textbox").first().fill("My edited draft text");
  await page.getByRole("button", { name: "Approve my edited draft" }).click();
  await expect(page.getByText("Approved with your edits.")).toBeVisible();
  await expect(page.getByText("Mock: draft edited.")).toBeVisible();
});

test("approval: reject", async ({ page }) => {
  await ask(page, "Please email the DPO");
  await page.getByRole("button", { name: "Reject" }).click();
  await expect(page.getByText("Rejected.", { exact: true })).toBeVisible();
});

test("error state and Try again", async ({ page }) => {
  await ask(page, "this will fail");
  const alert = page.getByRole("alert");
  await expect(alert).toContainText("Something went wrong.");
  await expect(alert).toContainText("Mock error");
  await alert.getByRole("button", { name: "Try again" }).click();
  // Retry resends the same text, so a second error appears and the old retry button goes away.
  await expect(page.getByRole("alert")).toHaveCount(2);
  await expect(page.getByRole("button", { name: "Try again" })).toHaveCount(1);
});

test("dropped connection shows an error", async ({ page }) => {
  await ask(page, "drop it");
  await expect(page.getByRole("alert")).toContainText("The connection dropped before the reply finished.");
});

test("EN/TR toggle switches UI strings", async ({ page }) => {
  await expect(page.getByRole("heading", { name: "Bank compliance assistant" })).toBeVisible();
  await page.getByRole("button", { name: "Türkçe" }).click();
  await expect(page.getByRole("heading", { name: "Banka uyum asistanı" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Gönder" })).toBeVisible();
  await expect(page.getByPlaceholder(/KVKK veya BDDK/)).toBeVisible();
  await page.getByRole("button", { name: "English" }).click();
  await expect(page.getByRole("heading", { name: "Bank compliance assistant" })).toBeVisible();
});

test.describe("mobile 390x844", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("examples scroll above the composer and send immediately", async ({ page }) => {
    const examples = page.locator(".example");
    await expect(examples).toHaveCount(4);
    for (const example of await examples.all()) {
      await example.evaluate((element) => element.scrollIntoView({ block: "end" }));
      const box = await example.boundingBox();
      const composer = await page.locator(".composer").boundingBox();
      expect(box).not.toBeNull();
      expect(composer).not.toBeNull();
      expect(box!.y).toBeGreaterThanOrEqual(0);
      expect(box!.y + box!.height).toBeLessThanOrEqual(composer!.y + 0.5); // sub-pixel rounding
    }
    const text = await examples.last().innerText();
    await examples.last().click();
    await expect(page.locator(".user-message")).toContainText(text.replace("↗", "").trim());
    await expect(page.getByRole("status").or(page.locator(".answer-card"))).toBeVisible();
    await expect(page.locator(".answer-card")).toBeVisible();
  });

  test("no horizontal overflow, even with long answer and approval card", async ({ page }) => {
    const overflow = () =>
      page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
    expect(await overflow()).toBe(false);
    await ask(page, "A".repeat(300)); // long unbroken word
    await page.getByRole("button", { name: "kvkk-6698-en p.4" }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    expect(await overflow()).toBe(false);
    await ask(page, "email please");
    await expect(page.getByText("Draft email, needs your approval")).toBeVisible();
    expect(await overflow()).toBe(false);
  });
});

for (const { width, height } of [{ width: 390, height: 844 }, { width: 360, height: 740 }]) {
  for (const colorScheme of ["light", "dark"] as const) {
  test(`examples remain tappable at ${width}x${height} in ${colorScheme} mode`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.emulateMedia({ colorScheme });
    await page.reload();
    const examples = page.locator(".example");
    await expect(examples).toHaveCount(4);
    for (const example of await examples.all()) {
      await example.evaluate((element) => element.scrollIntoView({ block: "end" }));
      const box = (await example.boundingBox())!;
      const composer = (await page.locator(".composer").boundingBox())!;
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.y + box.height).toBeLessThanOrEqual(composer.y + 0.5); // sub-pixel rounding
      await expect(example).toBeInViewport({ ratio: 0.99 }); // sub-pixel rounding
    }
  });
  }
}


test("model markup is shown as plain text, never run", async ({ page }) => {
  await ask(page, "xss check");
  await expect(page.getByText("<script>alert(1)</script>", { exact: false })).toBeVisible();
});

test("dark mode switch persists and has a translated label", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.reload();
  const toggle = page.getByRole("switch", { name: "Dark mode" });
  await expect(toggle).toHaveAttribute("aria-checked", "false");
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-checked", "true");
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.reload();
  await expect(toggle).toHaveAttribute("aria-checked", "true");
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.getByRole("button", { name: "Türkçe" }).click();
  await expect(page.getByRole("switch", { name: "Koyu tema" })).toHaveAttribute("aria-checked", "true");
});

test("dark mode uses a dark page background with readable title", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.reload();
  const body = page.locator("body");
  const lightBackground = await body.evaluate((element) => getComputedStyle(element).backgroundColor);
  await page.getByRole("switch", { name: "Dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  // Tailwind's color transitions run ~150 ms; read the settled colors.
  await page.waitForTimeout(400);
  const colors = await page.evaluate(() => {
    // Tailwind v4 emits oklch(); let the browser convert every color to sRGB.
    const toRgb = (css: string) => {
      const ctx = document.createElement("canvas").getContext("2d")!;
      ctx.fillStyle = css;
      ctx.fillRect(0, 0, 1, 1);
      const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
      return `rgb(${r}, ${g}, ${b})`;
    };
    return {
      background: toRgb(getComputedStyle(document.body).backgroundColor),
      title: toRgb(getComputedStyle(document.querySelector("h1")!).color),
      composer: toRgb(getComputedStyle(document.querySelector(".composer")!).backgroundColor),
    };
  });
  const luminance = (color: string) => {
    const channels = color.match(/[\d.]+/g)!.slice(0, 3).map(Number);
    const linear = channels.map((channel) => {
      const value = channel / 255;
      return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
  };
  const background = luminance(colors.background);
  const title = luminance(colors.title);
  expect(background).toBeLessThan(0.2);
  expect((Math.max(background, title) + 0.05) / (Math.min(background, title) + 0.05)).toBeGreaterThanOrEqual(4.5);
  expect(colors.composer).toBe(colors.background);
  await page.getByRole("switch", { name: "Dark mode" }).click();
  await expect(body).toHaveCSS("background-color", lightBackground);
});
