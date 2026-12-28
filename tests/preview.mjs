import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 940 },
  });
  page.setDefaultTimeout(4000);
  page.on("pageerror", console.error);
  await page.goto(pathToFileURL("docs/index.html").href);
  await page.locator("figure").first().waitFor();
  if (process.env.SCREENSHOTS)
    await page.screenshot({ path: "docs/images/Study.png", fullPage: true });
  for (const k of ["vgg", "res20"]) {
    await page.selectOption("#model", k);
    for (const b of await page.locator("nav button").all()) {
      await b.click();
      for (let i = 0; i <= 5; i++) {
        await page.fill("#amount", String(i));
        assert.equal(await page.locator("figure").count(), 4);
        assert(!/NaN|undefined/.test(await page.innerText("main")));
      }
    }
  }
  await page.selectOption("#control", "0");
  await page.setViewportSize({ width: 390, height: 844 });
  assert(
    await page.evaluate(() => document.documentElement.scrollWidth <= 390),
  );
  await page.click("summary");
  const dl = page.waitForEvent("download");
  await page.click("#csv");
  assert.equal((await dl).suggestedFilename(), "receptive-accuracy.csv");
  await page.goto("http://127.0.0.1:8765/");
  await page.click('a[href="/study.html"]');
  await page.click("#studio");
  await page.locator(".maps button").first().waitFor();
  console.log("Study tests passed");
} finally {
  await browser.close();
}
