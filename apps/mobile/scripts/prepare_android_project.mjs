/**
 * Idempotent patcher applied after `tauri android init` to configure Portrait Craft Mobile
 * for real Android devices:
 * 1. Camera + USB Host (OTG) + Photo library permissions for Sony ZV-E10 UVC monitoring,
 *    QR pairing scanner, and local RAW loading.
 * 2. Enables `usesCleartextTraffic="true"` in both AndroidManifest.xml and app/build.gradle.kts
 *    so the release APK's WebView can talk to the local Rust iroh P2P loopback proxy
 *    (`http://127.0.0.1:<ephemeral_port>`) and optional LAN hosts.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const REQUIRED_MANIFEST_ENTRIES = [
  {
    needle: 'android:name="android.permission.INTERNET"',
    tag: '    <uses-permission android:name="android.permission.INTERNET" />',
  },
  {
    needle: 'android:name="android.permission.ACCESS_NETWORK_STATE"',
    tag: '    <uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />',
  },
  {
    needle: 'android:name="android.permission.CAMERA"',
    tag: '    <uses-permission android:name="android.permission.CAMERA" />',
  },
  {
    needle: 'android:name="android.permission.READ_MEDIA_IMAGES"',
    tag: '    <uses-permission android:name="android.permission.READ_MEDIA_IMAGES" />',
  },
  {
    needle: 'android:name="android.permission.READ_EXTERNAL_STORAGE"',
    tag: '    <uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE" android:maxSdkVersion="32" />',
  },
  {
    needle: 'android:name="android.hardware.camera"',
    tag: '    <uses-feature android:name="android.hardware.camera" android:required="false" />',
  },
  {
    needle: 'android:name="android.hardware.camera.autofocus"',
    tag: '    <uses-feature android:name="android.hardware.camera.autofocus" android:required="false" />',
  },
  {
    needle: 'android:name="android.hardware.usb.host"',
    tag: '    <uses-feature android:name="android.hardware.usb.host" android:required="false" />',
  },
];

/**
 * Idempotently inject required permissions, USB OTG features, and cleartext loopback flag
 * into a Tauri-generated AndroidManifest.xml string.
 */
export function patchAndroidManifestXml(xmlText) {
  let out = String(xmlText);

  const missingTags = REQUIRED_MANIFEST_ENTRIES.filter((entry) => !out.includes(entry.needle)).map(
    (entry) => entry.tag,
  );

  if (missingTags.length > 0) {
    const appIdx = out.indexOf("<application");
    if (appIdx === -1) {
      throw new Error("AndroidManifest.xml 中未找到 <application> 节点。");
    }
    const block = `${missingTags.join("\n")}\n\n`;
    out = `${out.slice(0, appIdx)}${block}${out.slice(appIdx)}`;
  }

  // Ensure Release APK permits WebView loopback access to http://127.0.0.1:<p2p_port>.
  if (/android:usesCleartextTraffic\s*=\s*"[^"]*"/.test(out)) {
    out = out.replace(
      /android:usesCleartextTraffic\s*=\s*"[^"]*"/g,
      'android:usesCleartextTraffic="true"',
    );
  } else {
    out = out.replace(/<application(\s)/, '<application android:usesCleartextTraffic="true"$1');
  }

  return out;
}

/**
 * Idempotently ensure Tauri's generated app/build.gradle.kts does not flip
 * usesCleartextTraffic back to "false" in release builds.
 */
export function patchAppBuildGradleKts(ktsText) {
  return String(ktsText).replace(
    /manifestPlaceholders\s*\[\s*"usesCleartextTraffic"\s*\]\s*=\s*"false"/g,
    'manifestPlaceholders["usesCleartextTraffic"] = "true"',
  );
}

function runCli() {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const androidRoot = path.resolve(scriptDir, "../src-tauri/gen/android");
  const manifestPath = path.join(androidRoot, "app/src/main/AndroidManifest.xml");
  const gradlePath = path.join(androidRoot, "app/build.gradle.kts");

  if (!fs.existsSync(manifestPath)) {
    console.error(
      `[prepare_android_project] 未找到 ${manifestPath}，请先运行 tauri android init。`,
    );
    process.exit(1);
  }

  const origManifest = fs.readFileSync(manifestPath, "utf8");
  const nextManifest = patchAndroidManifestXml(origManifest);
  fs.writeFileSync(manifestPath, nextManifest, "utf8");
  console.log(`[prepare_android_project] 已修补权限与本地回环策略：${manifestPath}`);

  if (fs.existsSync(gradlePath)) {
    const origGradle = fs.readFileSync(gradlePath, "utf8");
    const nextGradle = patchAppBuildGradleKts(origGradle);
    if (nextGradle !== origGradle) {
      fs.writeFileSync(gradlePath, nextGradle, "utf8");
      console.log(`[prepare_android_project] 已更新 Release usesCleartextTraffic：${gradlePath}`);
    }
  }
}

const invokedPath = process.argv[1];
if (invokedPath && pathToFileURL(path.resolve(invokedPath)).href === import.meta.url) {
  runCli();
}
