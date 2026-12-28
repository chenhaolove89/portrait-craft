import assert from "node:assert/strict";
import test from "node:test";
import { applyReleasesToState } from "../src/hooks/useGitHubSync.ts";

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
