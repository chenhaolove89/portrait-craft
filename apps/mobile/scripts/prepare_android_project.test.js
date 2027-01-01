import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";
import { patchAndroidManifestXml, syncAndroidResources } from "./prepare_android_project.mjs";

it("syncs the three controlled Android resource sets twice without losing Tauri keys", () => {
  const bridge = fileURLToPath(new URL("../android-bridge", import.meta.url));
  const main = fs.mkdtempSync(path.join(os.tmpdir(), "pc-mobile-res-"));
  try {
    fs.mkdirSync(path.join(main, "res/values"), { recursive: true });
    fs.writeFileSync(path.join(main, "res/values/strings.xml"),
      '<resources><string name="app_name">Old</string><string name="custom">Kept</string></resources>');
    const snapshot = () => {
      syncAndroidResources(bridge, main);
      return ["values/strings.xml", "values-ja/strings.xml", "values-zh-rCN/strings.xml", "xml/locales_config.xml"]
        .map((file) => fs.readFileSync(path.join(main, "res", file), "utf8"));
    };
    const first = snapshot();
    expect(snapshot()).toEqual(first);
    expect(first[0]).toContain("Kept");
    expect(first[0].match(/name="app_name"/g)).toHaveLength(1);
    expect(first[1]).toContain("モバイル");
    expect(first[2]).toContain("移动版");
    expect(first[3]).toContain('android:name="ja"');
    const xml = patchAndroidManifestXml('<manifest><application android:label="Old"></application></manifest>');
    expect(patchAndroidManifestXml(xml)).toBe(xml);
    expect(xml).toContain('android:localeConfig="@xml/locales_config"');
  } finally {
    fs.rmSync(main, { recursive: true, force: true });
  }
});
