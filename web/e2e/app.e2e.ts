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


test("model markup is shown as plain text, never run", async ({ page }) => {
  await ask(page, "xss check");
  await expect(page.getByText("<script>alert(1)</script>", { exact: false })).toBeVisible();
});
