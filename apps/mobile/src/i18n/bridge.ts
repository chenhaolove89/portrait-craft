import { t } from "./index";

export interface CodedNotice {
  hintCode?: string;
  hintParams?: { model?: string };
  menuTipCode?: string;
  errorCode?: string;
}

// Native text is the fallback for older bridges. Never interpolate arbitrary native fields.
export function bridgeText(code: unknown, fallback: unknown, params?: CodedNotice["hintParams"]): string {
  const model = typeof params?.model === "string" && params.model.trim()
    ? params.model.slice(0, 64)
    : t("camera.otg");
  switch (code) {
    case "usbDenied": return t("bridge.usbDenied");
    case "usbDetached": return t("bridge.usbDetached");
    case "usbStopped": return t("bridge.usbStopped");
    case "usbRegister": return t("bridge.usbRegister");
    case "usbUnsupported": return t("bridge.usbUnsupported");
    case "usbMissing": return t("bridge.usbMissing");
    case "usbAllow": return t("bridge.usbAllow", { model });
    case "usbConnecting": return t("bridge.usbConnecting", { model });
    case "usbReady": return t("bridge.usbReady", { model });
    case "usbRetry": return t("bridge.usbRetry");
    case "usbStorage": return t("bridge.usbStorage");
    case "usbMode": return t("bridge.usbMode");
    case "usbInterface": return t("bridge.usbInterface");
    case "usbEndpoints": return t("bridge.usbEndpoints");
    case "usbOpen": return t("bridge.usbOpen");
    case "usbBusy": return t("bridge.usbBusy");
    case "usbSession": return t("bridge.usbSession");
    case "usbTransfer": return t("bridge.usbTransfer");
    case "liveUnavailable": return t("bridge.liveUnavailable");
    case "shutterOffline": return t("bridge.shutterOffline");
    case "shutterFailed": return t("bridge.shutterFailed");
    case "menuSony": return t("bridge.menuSony");
    case "menuCanon": return t("bridge.menuCanon");
    case "menuNikon": return t("bridge.menuNikon");
    case "menuFujifilm": return t("bridge.menuFujifilm");
    case "menuPanasonic": return t("bridge.menuPanasonic");
    case "menuGeneric": return t("bridge.menuGeneric");
    case "ftpFailed": return t("bridge.ftpFailed");
    case "downloadSource": return t("bridge.downloadSource");
    case "downloadFailed": return t("bridge.downloadFailed");
    case "installMissing": return t("bridge.installMissing");
    case "installPermission": return t("bridge.installPermission");
    case "installFailed": return t("bridge.installFailed");
    case "tsnetFailed": return t("bridge.tsnetFailed");
    case "browserFailed": return t("bridge.browserFailed");
    case "screenFailed": return t("bridge.screenFailed");
    default: return typeof fallback === "string" ? fallback : "";
  }
}
