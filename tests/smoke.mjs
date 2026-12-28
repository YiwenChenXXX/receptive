import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const b = await chromium.launch({ channel: "chrome", headless: true });
try {
  const p = await b.newPage({ viewport: { width: 1280, height: 940 } });
  p.setDefaultTimeout(6000);
  p.on("pageerror", (e) => console.error(e));
  await p.goto("http://127.0.0.1:8765/");
  const click = (t) => p.getByText(t, { exact: true }).first().click();
  await p.locator(".maps button").first().waitFor();
  console.log((await p.locator("body").innerText()).slice(0, 400));
  if (process.env.SCREENSHOTS)
    await p.screenshot({ path: "docs/images/Studio.png" });
  await p.getByLabel("Target class").selectOption("5");
  await p.getByText(/Grad-CAM for Dog/).waitFor();
  await p.getByLabel("Method").selectOption("Integrated gradients");
  await p.getByText(/Integrated gradients of the class/).waitFor();
  await p.locator(".title select").selectOption("vgg");
  await p.getByText(/features.27 · 2²/).waitFor();
  await p.locator(".maps button").nth(2).click();
  await p.locator("input[type=file]").setInputFiles({
    name: "sample.png",
    mimeType: "image/png",
    buffer: await (
      await p.request.get("http://127.0.0.1:8765/sample/1")
    ).body(),
  });
  await p.getByText("Custom image").waitFor();
  await click("Convolution");
  await click("▶ Play");
  await click("Pause");
  await click("Experiments");
  if (process.env.SCREENSHOTS)
    await p.screenshot({ path: "docs/images/Experiment.png", fullPage: true });
  await click("Random pixels");
  assert.equal(await p.locator("polyline").count(), 4);
  await click("Error analysis");
  await p.locator("canvas").first().waitFor();
  await p.locator(".four button").first().click();
  await p.locator(".maps button").first().waitFor();
  await p.setViewportSize({ width: 390, height: 800 });
  assert(await p.evaluate(() => document.documentElement.scrollWidth <= 390));
  console.log("passed");
} finally {
  await b.close();
}
