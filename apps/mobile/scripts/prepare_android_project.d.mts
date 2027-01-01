export function patchAndroidManifestXml(xmlText: string): string;
export function computeAndroidVersionCode(versionStr: string): number;
export function patchTauriProperties(propsText: string, versionStr: string): string;
export function patchAppBuildGradleKts(
  ktsText: string,
  options?: { includeTsnetAar?: boolean; versionCode?: number; versionName?: string },
): string;
export function patchFilePathsXml(xmlText: string): string;
export function buildPatchedMainActivityKt(packageName: string): string;
export function rewriteKotlinPackage(sourceText: string, packageName: string): string;
export function listNativeBridgeKotlinFiles(bridgeSrcDir?: string): string[];
export function syncAndroidResources(bridgeSrcDir: string, mainDir: string): void;
