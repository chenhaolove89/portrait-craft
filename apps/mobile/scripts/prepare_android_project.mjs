/**
 * Idempotent patcher applied after `tauri android init` to configure Portrait Craft Mobile
 * for real Android devices:
 * 1. Camera + USB Host (OTG) + Wi-Fi state + Photo library + REQUEST_INSTALL_PACKAGES permissions for
 *    multi-brand USB PTP tethering (Sony/Canon/Nikon/Fujifilm/Panasonic/Generic), embedded wireless FTP,
 *    QR pairing scanner, local RAW loading, and in-app updates.
 * 2. Enables `usesCleartextTraffic="true"` in both AndroidManifest.xml and app/build.gradle.kts
 *    so the release APK's WebView can talk to local loopback proxies (iroh/tsnet + local camera HTTP stream).
 * 3. Injects USB_DEVICE_ATTACHED intent filter + usb_device_filter.xml (multi-brand camera VIDs + PTP class 6).
 * 4. Copies all native Kotlin bridge & protocol adapter files from `apps/mobile/android-bridge/*.kt`
 *    and wires lazy `ensureBridge()` into `MainActivity.kt` (`onCreate`, `onWebViewCreate`, `onNewIntent`, `onDestroy`).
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
    needle: 'android:name="android.permission.ACCESS_WIFI_STATE"',
    tag: '    <uses-permission android:name="android.permission.ACCESS_WIFI_STATE" />',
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
    needle: 'android:name="android.permission.REQUEST_INSTALL_PACKAGES"',
    tag: '    <uses-permission android:name="android.permission.REQUEST_INSTALL_PACKAGES" />',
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

const USB_ACTIVITY_ATTACH_BLOCK = `            <intent-filter>
                <action android:name="android.hardware.usb.action.USB_DEVICE_ATTACHED" />
            </intent-filter>
            <meta-data
                android:name="android.hardware.usb.action.USB_DEVICE_ATTACHED"
                android:resource="@xml/usb_device_filter" />`;

/**
 * Idempotently inject required permissions, USB OTG attach filters, and cleartext loopback flag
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

  // Ensure Release APK permits WebView loopback access to http://127.0.0.1:<port>.
  if (/android:usesCleartextTraffic\s*=\s*"[^"]*"/.test(out)) {
    out = out.replace(
      /android:usesCleartextTraffic\s*=\s*"[^"]*"/g,
      'android:usesCleartextTraffic="true"',
    );
  } else {
    out = out.replace(/<application(\s)/, '<application android:usesCleartextTraffic="true"$1');
  }

  out = out.replace(/<application\b[^>]*>/, (tag) => {
    const clean = tag.replace(/\s+android:(?:localeConfig|label)\s*=\s*["'][^"']*["']/g, "");
    return clean.replace("<application", '<application android:localeConfig="@xml/locales_config" android:label="@string/app_name"');
  });

  // Ensure MainActivity uses singleTask so USB_DEVICE_ATTACHED intents reuse the live WebView
  // instead of spawning a duplicate Activity that fights over the same USB camera interface.
  if (/<activity\b[^>]*>/.test(out)) {
    out = out.replace(/<activity\b([^>]*)>/, (full, attrs) => {
      if (/android:launchMode\s*=/.test(attrs)) {
        return full.replace(/android:launchMode\s*=\s*"[^"]*"/, 'android:launchMode="singleTask"');
      }
      return `<activity android:launchMode="singleTask"${attrs}>`;
    });
  }

  // Inject USB_DEVICE_ATTACHED filter on MainActivity so plugging an OTG camera grants USB permission directly.
  if (!out.includes("android.hardware.usb.action.USB_DEVICE_ATTACHED")) {
    const closeActIdx = out.indexOf("</activity>");
    if (closeActIdx !== -1) {
      out = `${out.slice(0, closeActIdx)}${USB_ACTIVITY_ATTACH_BLOCK}\n        ${out.slice(closeActIdx)}`;
    }
  }

  return out;
}

/**
 * Compute a strictly monotonic Android integer versionCode for SemVer stable and prerelease versions
 * so devices can upgrade in-place across v0.4.0 -> v0.5.0-beta.1 -> v0.5.0-beta.2 -> v0.5.0-rc.1 -> v0.5.0.
 *
 * Layout: major * 1_000_000 + minor * 10_000 + patch * 100 + stageOffset
 *   - alpha.N ->  1..20
 *   - beta.N  -> 21..70
 *   - rc.N    -> 71..98
 *   - stable  -> 99
 */
export function computeAndroidVersionCode(versionStr) {
  const cleaned = String(versionStr || "").trim().replace(/^[vV]/, "");
  const m =
    /^(\d+)\.(\d+)\.(\d+)(?:-(alpha|beta|rc|dev)(?:\.(\d+))?|\.?([ab]|rc|dev)(\d+))?$/i.exec(
      cleaned,
    );
  if (!m) {
    throw new Error(`无法解析 Android 版本号：${versionStr}`);
  }
  const major = Number(m[1]);
  const minor = Number(m[2]);
  const patch = Number(m[3]);
  const rawKind = (m[4] || m[6] || "").toLowerCase();
  const rawNum = Number(m[5] ?? m[7] ?? 1);

  let stageOffset = 99;
  if (rawKind === "dev") {
    stageOffset = 0;
  } else if (rawKind === "a" || rawKind === "alpha") {
    stageOffset = Math.min(20, Math.max(1, rawNum));
  } else if (rawKind === "b" || rawKind === "beta") {
    stageOffset = 20 + Math.min(50, Math.max(1, rawNum));
  } else if (rawKind === "rc") {
    stageOffset = 70 + Math.min(28, Math.max(1, rawNum));
  }

  return major * 1_000_000 + minor * 10_000 + patch * 100 + stageOffset;
}

/**
 * Idempotently synchronize `tauri.android.versionCode` and `tauri.android.versionName`
 * inside `src-tauri/gen/android/app/tauri.properties`.
 */
export function patchTauriProperties(propsText, versionStr) {
  const versionName = String(versionStr || "").trim().replace(/^[vV]/, "");
  const versionCode = computeAndroidVersionCode(versionName);
  const lines = String(propsText || "")
    .split(/\r?\n/)
    .filter((line) => line.length > 0);
  let hasCode = false;
  let hasName = false;
  const next = lines.map((line) => {
    if (/^\s*tauri\.android\.versionCode\s*=/.test(line)) {
      hasCode = true;
      return `tauri.android.versionCode=${versionCode}`;
    }
    if (/^\s*tauri\.android\.versionName\s*=/.test(line)) {
      hasName = true;
      return `tauri.android.versionName=${versionName}`;
    }
    return line;
  });
  if (!hasCode) next.push(`tauri.android.versionCode=${versionCode}`);
  if (!hasName) next.push(`tauri.android.versionName=${versionName}`);
  return `${next.join("\n")}\n`;
}

/**
 * Idempotently ensure Tauri's generated app/build.gradle.kts does not flip
 * usesCleartextTraffic back to "false" in release builds, pins monotonic `versionCode`
 * (surviving `tauri android build` regenerating `tauri.properties`), and when
 * `portrait_tsnet.aar` is present, wires `implementation(files("libs/portrait_tsnet.aar"))`.
 * @param {string} ktsText
 * @param {{ includeTsnetAar?: boolean, versionCode?: number, versionName?: string }} [options]
 */
export function patchAppBuildGradleKts(ktsText, options = {}) {
  let out = String(ktsText).replace(
    /manifestPlaceholders\s*\[\s*"usesCleartextTraffic"\s*\]\s*=\s*"false"/g,
    'manifestPlaceholders["usesCleartextTraffic"] = "true"',
  );
  if (typeof options?.versionCode === "number" && Number.isInteger(options.versionCode) && options.versionCode > 0) {
    if (/^\s*versionCode\s*=\s*.+$/m.test(out)) {
      out = out.replace(/^(\s*)versionCode\s*=\s*.+$/m, `$1versionCode = ${options.versionCode}`);
    }
  }
  if (typeof options?.versionName === "string" && options.versionName.trim()) {
    const cleanName = options.versionName.trim().replace(/^[vV]/, "");
    if (/^\s*versionName\s*=\s*.+$/m.test(out)) {
      out = out.replace(/^(\s*)versionName\s*=\s*.+$/m, `$1versionName = "${cleanName}"`);
    }
  }
  if (options?.includeTsnetAar && !out.includes('files("libs/portrait_tsnet.aar")')) {
    const depIdx = out.indexOf("dependencies {");
    if (depIdx !== -1) {
      const insertAt = depIdx + "dependencies {".length;
      out =
        out.slice(0, insertAt) +
        '\n    implementation(files("libs/portrait_tsnet.aar"))' +
        out.slice(insertAt);
    }
  }
  return out;
}

/**
 * Idempotently ensure res/xml/file_paths.xml exposes cache-path & files-path for in-app APK FileProvider installs.
 */
export function patchFilePathsXml(xmlText) {
  let out = String(xmlText || "").trim();
  if (!out || !out.includes("</paths>")) {
    return `<?xml version="1.0" encoding="utf-8"?>
<paths xmlns:android="http://schemas.android.com/apk/res/android">
  <external-path name="my_images" path="." />
  <cache-path name="my_cache_images" path="." />
  <files-path name="pc_files" path="." />
</paths>
`;
  }
  const additions = [];
  if (!out.includes("<cache-path")) {
    additions.push('  <cache-path name="my_cache_images" path="." />');
  }
  if (!out.includes("<files-path")) {
    additions.push('  <files-path name="pc_files" path="." />');
  }
  if (additions.length === 0) return out + "\n";
  return out.replace("</paths>", `${additions.join("\n")}\n</paths>`) + "\n";
}

/**
 * Build the patched MainActivity.kt wiring PortraitCraftAndroidBridge via a lazy `ensureBridge()`
 * helper so `onWebViewCreate` works regardless of whether Wry invokes it synchronously inside `super.onCreate`.
 */
export function buildPatchedMainActivityKt(packageName) {
  const pkg = String(packageName || "dev.portraitcraft.mobile").trim();
  return `package ${pkg}

import android.content.Intent
import android.os.Bundle
import android.webkit.WebView
import androidx.activity.enableEdgeToEdge

class MainActivity : TauriActivity() {
  private var pcBridge: PortraitCraftAndroidBridge? = null

  private fun ensureBridge(): PortraitCraftAndroidBridge {
    val existing = pcBridge
    if (existing != null) return existing
    val created = PortraitCraftAndroidBridge(this)
    pcBridge = created
    return created
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    ensureBridge().handleIntent(intent)
  }

  override fun onWebViewCreate(webView: WebView) {
    super.onWebViewCreate(webView)
    ensureBridge().attachWebView(webView)
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    ensureBridge().handleIntent(intent)
  }

  override fun onDestroy() {
    pcBridge?.shutdown()
    pcBridge = null
    super.onDestroy()
  }
}
`;
}

/** Rewrite the leading Kotlin `package ...` line to match the generated Tauri Android package. */
export function rewriteKotlinPackage(sourceText, packageName) {
  const pkg = String(packageName || "dev.portraitcraft.mobile").trim();
  const text = String(sourceText);
  if (/^\s*package\s+[^\r\n]+/m.test(text)) {
    return text.replace(/^\s*package\s+[^\r\n]+/m, `package ${pkg}`);
  }
  return `package ${pkg}\n\n${text}`;
}

/**
 * List all production Kotlin source files under `android-bridge/` in deterministic sorted order.
 * Excludes `*Test.kt` files and enforces that core bridge entrypoints exist.
 */
export function listNativeBridgeKotlinFiles(bridgeSrcDir) {
  const dir =
    bridgeSrcDir ||
    path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../android-bridge");
  if (!fs.existsSync(dir)) return [];
  const files = fs
    .readdirSync(dir, { withFileTypes: true })
    .filter(
      (entry) =>
        entry.isFile() &&
        entry.name.endsWith(".kt") &&
        !entry.name.endsWith("Test.kt") &&
        !entry.name.endsWith("Tests.kt"),
    )
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b));
  return files;
}

function findFileRecursive(rootDir, targetFilename) {
  if (!fs.existsSync(rootDir)) return null;
  const entries = fs.readdirSync(rootDir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(rootDir, entry.name);
    if (entry.isFile() && entry.name === targetFilename) {
      return full;
    }
    if (entry.isDirectory()) {
      const hit = findFileRecursive(full, targetFilename);
      if (hit) return hit;
    }
  }
  return null;
}

// Keep generated Tauri identifiers and unrelated Gradle resources intact.
export function syncAndroidResources(bridgeSrcDir, mainDir) {
  for (const folder of ["values", "values-zh-rCN", "values-ja", "xml"]) {
    const name = folder === "xml" ? "locales_config.xml" : "strings.xml";
    const source = fs.readFileSync(path.join(bridgeSrcDir, "res", folder, name), "utf8");
    const target = path.join(mainDir, "res", folder, name);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    const previous = fs.existsSync(target) ? fs.readFileSync(target, "utf8") : "";
    let next = source;
    if (previous && folder !== "xml") {
      next = previous;
      for (const [entry, key] of source.matchAll(/<string name="(\w+)">[^<]*<\/string>/g)) {
        const existing = new RegExp(`<string\\b[^>]*\\bname=["']${key}["'][^>]*>[\\s\\S]*?<\\/string>`);
        next = existing.test(next)
          ? next.replace(existing, entry)
          : next.replace("</resources>", `    ${entry}\n</resources>`);
      }
    }
    if (next !== previous) fs.writeFileSync(target, next, "utf8");
  }
}

function runCli() {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const bridgeSrcDir = path.resolve(scriptDir, "../android-bridge");
  const androidRoot = path.resolve(scriptDir, "../src-tauri/gen/android");
  const mainDir = path.join(androidRoot, "app/src/main");
  const manifestPath = path.join(mainDir, "AndroidManifest.xml");
  const gradlePath = path.join(androidRoot, "app/build.gradle.kts");

  if (!fs.existsSync(manifestPath)) {
    console.error(
      `[prepare_android_project] 未找到 ${manifestPath}，请先运行 tauri android init。`,
    );
    process.exit(1);
  }

  // 1. Patch AndroidManifest.xml
  const origManifest = fs.readFileSync(manifestPath, "utf8");
  const nextManifest = patchAndroidManifestXml(origManifest);
  fs.writeFileSync(manifestPath, nextManifest, "utf8");
  console.log(`[prepare_android_project] 已修补权限、USB 过滤与本地回环策略：${manifestPath}`);

  // 2. Copy optional gomobile portrait_tsnet.aar & patch app/build.gradle.kts + app/tauri.properties
  const mobilePkgPath = path.resolve(scriptDir, "../package.json");
  let mobileVersionName = "";
  let mobileVersionCode;
  if (fs.existsSync(mobilePkgPath)) {
    const mobilePkg = JSON.parse(fs.readFileSync(mobilePkgPath, "utf8"));
    if (mobilePkg?.version) {
      mobileVersionName = String(mobilePkg.version).trim();
      mobileVersionCode = computeAndroidVersionCode(mobileVersionName);
    }
  }

  const tsnetAarSrc = path.join(bridgeSrcDir, "libs/portrait_tsnet.aar");
  const hasTsnetAar = fs.existsSync(tsnetAarSrc);
  if (hasTsnetAar) {
    const appLibsDir = path.join(androidRoot, "app/libs");
    fs.mkdirSync(appLibsDir, { recursive: true });
    const tsnetAarDst = path.join(appLibsDir, "portrait_tsnet.aar");
    fs.copyFileSync(tsnetAarSrc, tsnetAarDst);
    console.log(`[prepare_android_project] 已注入内嵌 Tailscale AAR：${tsnetAarDst}`);
  }
  if (fs.existsSync(gradlePath)) {
    const origGradle = fs.readFileSync(gradlePath, "utf8");
    const nextGradle = patchAppBuildGradleKts(origGradle, {
      includeTsnetAar: hasTsnetAar,
      versionCode: mobileVersionCode,
      versionName: mobileVersionName || undefined,
    });
    if (nextGradle !== origGradle) {
      fs.writeFileSync(gradlePath, nextGradle, "utf8");
      console.log(
        `[prepare_android_project] 已更新 app/build.gradle.kts（cleartext=${true}, tsnetAar=${hasTsnetAar}, versionCode=${mobileVersionCode ?? "default"}）：${gradlePath}`,
      );
    }
  }

  const tauriPropsPath = path.join(androidRoot, "app/tauri.properties");
  if (mobileVersionName) {
    const origProps = fs.existsSync(tauriPropsPath)
      ? fs.readFileSync(tauriPropsPath, "utf8")
      : "";
    const nextProps = patchTauriProperties(origProps, mobileVersionName);
    fs.writeFileSync(tauriPropsPath, nextProps, "utf8");
    console.log(
      `[prepare_android_project] 已同步 Android 版本号：versionName=${mobileVersionName}, versionCode=${mobileVersionCode}`,
    );
  }

  // 3. Install res/xml/usb_device_filter.xml & ensure res/xml/file_paths.xml
  syncAndroidResources(bridgeSrcDir, mainDir);
  const resXmlDir = path.join(mainDir, "res/xml");
  fs.mkdirSync(resXmlDir, { recursive: true });
  const usbFilterSrc = path.join(bridgeSrcDir, "usb_device_filter.xml");
  const usbFilterDst = path.join(resXmlDir, "usb_device_filter.xml");
  if (fs.existsSync(usbFilterSrc)) {
    fs.copyFileSync(usbFilterSrc, usbFilterDst);
    console.log(`[prepare_android_project] 已写入 USB 过滤配置：${usbFilterDst}`);
  }

  const filePathsDst = path.join(resXmlDir, "file_paths.xml");
  const origFilePaths = fs.existsSync(filePathsDst) ? fs.readFileSync(filePathsDst, "utf8") : "";
  fs.writeFileSync(filePathsDst, patchFilePathsXml(origFilePaths), "utf8");
  console.log(`[prepare_android_project] 已确认 FileProvider 路径配置：${filePathsDst}`);

  // 4. Inject native Kotlin Sony PTP USB + APK Updater bridge alongside MainActivity.kt
  const mainActivityPath =
    findFileRecursive(path.join(mainDir, "java"), "MainActivity.kt") ||
    findFileRecursive(path.join(mainDir, "kotlin"), "MainActivity.kt");
  if (!mainActivityPath) {
    console.error(`[prepare_android_project] 未找到生成的 MainActivity.kt（位于 ${mainDir}）`);
    process.exit(1);
  }

  const origMainKt = fs.readFileSync(mainActivityPath, "utf8");
  const pkgMatch = origMainKt.match(/^\s*package\s+([A-Za-z0-9_.]+)/m);
  const packageName = pkgMatch ? pkgMatch[1] : "dev.portraitcraft.mobile";
  const ktTargetDir = path.dirname(mainActivityPath);

  const ktFiles = listNativeBridgeKotlinFiles(bridgeSrcDir);
  for (const required of ["SonyPtpUsbDriver.kt", "PortraitCraftAndroidBridge.kt"]) {
    if (!ktFiles.includes(required)) {
      console.error(`[prepare_android_project] 缺少核心原生桥接文件：${path.join(bridgeSrcDir, required)}`);
      process.exit(1);
    }
  }

  for (const ktFile of ktFiles) {
    const src = path.join(bridgeSrcDir, ktFile);
    const dst = path.join(ktTargetDir, ktFile);
    const content = rewriteKotlinPackage(fs.readFileSync(src, "utf8"), packageName);
    fs.writeFileSync(dst, content, "utf8");
    console.log(`[prepare_android_project] 已注入原生 Kotlin 桥接类：${dst}`);
  }

  fs.writeFileSync(mainActivityPath, buildPatchedMainActivityKt(packageName), "utf8");
  console.log(`[prepare_android_project] 已更新 MainActivity.kt 绑定原生桥：${mainActivityPath}`);
}

const invokedPath = process.argv[1];
if (invokedPath && pathToFileURL(path.resolve(invokedPath)).href === import.meta.url) {
  runCli();
}
