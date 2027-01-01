import { tr } from "../i18n";
export interface OriginalSaveHandle {
  createWritable: () => Promise<WritableStream<Uint8Array>>;
}

export type OriginalSavePicker = (options: {
  suggestedName: string;
}) => Promise<OriginalSaveHandle>;

function browserSavePicker(): OriginalSavePicker | undefined {
  const picker = (window as unknown as { showSaveFilePicker?: OriginalSavePicker }).showSaveFilePicker;
  return picker?.bind(window);
}

/** Stream to a user-chosen file when supported; never invent a local library path. */
export async function saveOriginalFile(
  download: () => Promise<Response>,
  filename: string,
  picker: OriginalSavePicker | undefined = browserSavePicker(),
): Promise<boolean> {
  if (picker) {
    let handle: OriginalSaveHandle;
    try {
      // The browser requires the button's activation before any network wait.
      handle = await picker({ suggestedName: filename });
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === "AbortError") return false;
      throw reason;
    }
    const response = await download();
    if (!response.body) throw new Error(tr("originalTransfer.browserCannotStreamOriginalsUseA"));
    await response.body.pipeTo(await handle.createWritable());
    return true;
  }

  // Older webviews cannot stream to disk. The explicit download still contains
  // the exact original bytes; matching later verifies their real SHA-256.
  const response = await download();
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return true;
}
