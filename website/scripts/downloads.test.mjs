import assert from "node:assert/strict";
import test from "node:test";
import { applyReleasesToState, RELEASES_URL } from "../src/hooks/useGitHubSync.ts";

function release(tag, names, extra = {}) {
  return {
    tag_name: tag,
    prerelease: tag.includes("-beta."),
    assets: names.map((name) => ({
      name, size: 123, browser_download_url: `https://example.org/${tag}/${name}`,
    })),
    ...extra,
  };
}

const stable = release("v0.4.1", [
  "SHA256SUMS_macOS.txt", "app-arm64.dmg", "app.msi", "app.exe", "app.apk", "SHA256SUMS.txt",
]);
const winBeta = release("v0.4.2-beta.2", ["app.exe", "app.apk", "SHA256SUMS.txt"]);
const macBeta = release("mac-preview-0.4.2-beta.2", ["app-arm64.dmg", "SHA256SUMS.txt"]);
const metalTag = "mac-metal-0.4.2-beta.2-b7b9d2e4";
const metalDmg = "Portrait-Craft-Preview-0.4.2-beta.2-metal-b7b9d2e4-arm64.dmg";
const metal = release(metalTag, [metalDmg, "SHA256SUMS.txt"]);
for (const asset of metal.assets) {
  asset.browser_download_url = `${RELEASES_URL}/download/${metalTag}/${asset.name}`;
  asset.size = asset.name === metalDmg ? 450767310 : 127;
}

test("stable and beta assets and checksums stay with their own platform and release", () => {
  const state = applyReleasesToState([macBeta, winBeta, stable]);
  assert.equal(state.macStable.dmgUrl, "https://example.org/v0.4.1/app-arm64.dmg");
  assert.equal(state.macStable.shaUrl, "https://example.org/v0.4.1/SHA256SUMS_macOS.txt");
  assert.equal(state.shaUrl, "https://example.org/v0.4.1/SHA256SUMS.txt");
  assert.equal(state.macPreview.dmgUrl, "https://example.org/mac-preview-0.4.2-beta.2/app-arm64.dmg");
  assert.equal(state.macPreview.shaUrl, "https://example.org/mac-preview-0.4.2-beta.2/SHA256SUMS.txt");
  assert.equal(state.beta.winUrl, "https://example.org/v0.4.2-beta.2/app.exe");
  assert.equal(state.beta.apkUrl, "https://example.org/v0.4.2-beta.2/app.apk");
  assert.equal(state.beta.shaUrl, "https://example.org/v0.4.2-beta.2/SHA256SUMS.txt");
});

test("a Windows-only stable update leaves the Mac version and Mac beta intact", () => {
  const state = applyReleasesToState([release("v0.4.2", ["new.exe"]), stable, winBeta, macBeta]);
  assert.equal(state.beta, null);
  assert.equal(state.macStable.version, "0.4.1");
  assert.equal(state.macPreview.version, "0.4.2-beta.2");
  assert.equal(state.exeUrl, "https://example.org/v0.4.2/new.exe");
});

test("Mac stable catches up and retires the beta, including cached data", () => {
  const prev = applyReleasesToState([stable, macBeta]);
  const state = applyReleasesToState([release("v0.4.2", ["new_aarch64.dmg"]), stable, macBeta], prev);
  assert.equal(state.macStable.version, "0.4.2");
  assert.equal(state.macPreview, null);
});

test("ignore drafts, Intel and incomplete releases, and compare beta numbers numerically", () => {
  const state = applyReleasesToState([
    release("mac-preview-0.4.2-beta.13", ["draft-arm64.dmg"], { draft: true }),
    release("mac-preview-0.4.2-beta.12", ["app-x64.dmg"]),
    release("mac-preview-0.4.2-beta.11", ["SHA256SUMS.txt"]),
    release("mac-preview-0.4.2-beta.10", ["new-arm64.dmg"]),
    stable, macBeta,
  ]);
  assert.equal(state.macPreview.version, "0.4.2-beta.10");
  assert.equal(state.macPreview.shaUrl, null);
});

test("a delayed release feed cannot replace the current Mac build with an old archive", () => {
  const state = applyReleasesToState([
    release("v0.4.1", ["app.msi"]),
    release("v0.4.0", ["legacy_aarch64.dmg", "SHA256SUMS.txt"]),
    macBeta,
  ]);
  assert.equal(state.macStable.version, "0.4.1");
  assert.match(state.macStable.dmgUrl, /v0\.4\.1\/Portrait-Craft-Personal-0\.4\.1-arm64\.dmg$/);
  assert.equal(state.macPreview.version, "0.4.2-beta.2");
});

test("only the approved Metal build takes priority over the same Mac beta in either order", () => {
  const original = applyReleasesToState([stable, winBeta, macBeta]);
  for (const releases of [[metal, macBeta], [macBeta, metal]]) {
    const state = applyReleasesToState([...releases, stable, winBeta], original);
    assert.equal(state.macPreview.version, "0.4.2-beta.2");
    assert.equal(state.macPreview.dmgUrl, `${RELEASES_URL}/download/${metalTag}/${metalDmg}`);
    assert.equal(state.macPreview.metal, true);
    assert.equal(state.macPreview.dmgSize, "429.9 MB");
    assert.equal(state.macPreview.shaUrl, `${RELEASES_URL}/download/${metalTag}/SHA256SUMS.txt`);
    assert.equal(state.macPreview.releaseUrl, `${RELEASES_URL}/tag/${metalTag}`);
    assert.deepEqual(state.macStable, original.macStable);
    assert.deepEqual(state.beta, original.beta);
    assert.equal(state.exeUrl, original.exeUrl);
    assert.equal(state.apkUrl, original.apkUrl);
  }
});

test("other experiments and incomplete Metal releases do not enter the beta channel", () => {
  const dmg = metal.assets.find((a) => a.name === metalDmg);
  const sums = metal.assets.find((a) => a.name === "SHA256SUMS.txt");
  for (const change of [
    { tag_name: "mac-metal-0.4.2-beta.2-071e6ea1" },
    { tag_name: "mac-metal-0.5.0-beta.1-abcdef12" },
    { draft: true }, { prerelease: false },
    { assets: [dmg] }, { assets: [sums] },
    { assets: [{ ...dmg, size: dmg.size - 1 }, sums] },
    { assets: [{ ...dmg, browser_download_url: macBeta.assets[0].browser_download_url }, sums] },
    { assets: [dmg, { ...sums, size: 0 }] },
    { assets: [dmg, { ...sums, browser_download_url: macBeta.assets[1].browser_download_url }] },
  ]) {
    const state = applyReleasesToState([stable, winBeta, { ...metal, ...change }, macBeta]);
    assert.equal(state.macPreview.dmgUrl, macBeta.assets[0].browser_download_url);
    assert.equal(state.macStable.dmgUrl, stable.assets[1].browser_download_url);
    assert.equal(state.beta.tag, winBeta.tag_name);
  }
});

test("a newer Mac preview supersedes Metal and a newer Mac stable retires it", () => {
  const next = release("mac-preview-0.4.2-beta.10", ["new-arm64.dmg"]);
  const prev = applyReleasesToState([stable, winBeta, metal]);
  assert.equal(prev.macPreview.version, "0.4.2-beta.2");
  const updated = applyReleasesToState([stable, metal, next], prev);
  assert.equal(updated.macPreview.version, "0.4.2-beta.10");
  assert.equal(updated.macPreview.metal, undefined);
  assert.equal(applyReleasesToState([release("v0.4.2", ["new-arm64.dmg"]), metal], prev).macPreview, null);
});
