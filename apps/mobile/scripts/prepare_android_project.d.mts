export function patchAndroidManifestXml(xmlText: string): string;
export function patchAppBuildGradleKts(
  ktsText: string,
  options?: { includeTsnetAar?: boolean },
): string;
export function patchFilePathsXml(xmlText: string): string;
export function buildPatchedMainActivityKt(packageName: string): string;
export function rewriteKotlinPackage(sourceText: string, packageName: string): string;
export function listNativeBridgeKotlinFiles(bridgeSrcDir?: string): string[];
