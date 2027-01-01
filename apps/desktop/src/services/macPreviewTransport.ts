import { tr } from "../i18n";
/**
 * WKWebView drops an idle fetch after about a minute. A first local MLX
 * preview can take longer. Use WebKit's explicit XHR timeout on this route
 * only, with the same request body, headers, HTTP error handling and abort.
 */
export function isMacDesktop(): boolean {
  return typeof location !== "undefined" && location.protocol === "tauri:"
    && typeof navigator !== "undefined" && navigator.platform.startsWith("Mac");
}

export function usesMacPreviewTransport(url: string, init: RequestInit): boolean {
  return isMacDesktop() && init.method === "POST" && typeof init.body === "string"
    && /^http:\/\/(?:127\.0\.0\.1|localhost):\d+\/(?:api\/)?edit\/preview(?:\?|$)/.test(url);
}

export function fetchEngineResponse(url: string, init: RequestInit): Promise<Response> {
  if (!usesMacPreviewTransport(url, init)) return fetch(url, init);
  const { signal } = init;
  const abortError = () => signal?.reason ?? new DOMException("Aborted", "AbortError");
  if (signal?.aborted) return Promise.reject(abortError());
  const xhr = new XMLHttpRequest();
  const abort = () => xhr.abort();
  return new Promise<Response>((resolve, reject) => {
    xhr.open("POST", url, true);
    xhr.timeout = 25 * 60 * 1000;
    new Headers(init.headers).forEach((value, name) => xhr.setRequestHeader(name, value));
    xhr.onload = () => {
      if (xhr.status === 0) {
        reject(new TypeError(tr("macPreviewTransport.localPreviewUnavailable")));
        return;
      }
      const body = [204, 205, 304].includes(xhr.status) ? null : xhr.responseText;
      resolve(new Response(body, {
        status: xhr.status,
        headers: { "Content-Type": xhr.getResponseHeader("Content-Type") ?? "application/json" },
      }));
    };
    xhr.onerror = () => reject(new TypeError(tr("macPreviewTransport.localPreviewUnavailable")));
    xhr.ontimeout = () => reject(new DOMException(tr("macPreviewTransport.previewExceeded25MinutesCheckModel"), "TimeoutError"));
    xhr.onabort = () => reject(abortError());
    signal?.addEventListener("abort", abort, { once: true });
    xhr.send(init.body as string);
  }).finally(() => signal?.removeEventListener("abort", abort));
}
