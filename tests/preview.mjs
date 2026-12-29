import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { readFile } from "node:fs/promises";
const live = process.argv.includes("--live");
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 940 },
  });
  page.setDefaultTimeout(4000);
  page.on("pageerror", console.error);
  if (live) {
    const response = await page.goto(
      "https://yiwenchenxxx.github.io/receptive/",
    );
    assert.equal(response.status(), 200);
    assert.ok(
      (await response.body()).equals(await readFile("docs/index.html")),
      "Live page differs from docs/index.html",
    );
  } else {
    await page.goto(pathToFileURL("docs/index.html").href);
  }
  await page.locator("figure").first().waitFor();
  if (process.env.SCREENSHOTS)
    await page.screenshot({ path: "docs/images/Study.png", fullPage: true });
  if (process.env.SCREENSHOTS) {
    await page.screenshot({ path: "docs/images/Overview.png" });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: "/tmp/receptive-mobile.png" });
    await page.setViewportSize({ width: 1280, height: 940 });
  }
  assert.equal(await page.locator(".compare canvas").count(), 2);
  await page.fill("#wipe", "75");
  assert.match(await page.getAttribute(".compare", "style"), /75%/);
  await page.click("#next");
  assert.match(await page.innerText("#sampleInfo"), /#3646/);
  await page.click("#prev");
  assert.match(await page.innerText("#sampleInfo"), /#541/);
  assert.match(await page.innerText("#intervals"), /29.2.*25.6.*32.8/);
  await page.selectOption("#metricModel", "vgg");
  assert.equal(await page.inputValue("#model"), "vgg");
  await page.fill("#metricAmount", "2");
  assert.equal(await page.inputValue("#amount"), "2");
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
  if (!live) {
    await page.goto("http://127.0.0.1:8765/");
    await page.click('a[href="/study.html"]');
    await page.click("#studio");
    await page.locator(".maps button").first().waitFor();
  }
  console.log("Study tests passed");
} finally {
  await browser.close();
}
