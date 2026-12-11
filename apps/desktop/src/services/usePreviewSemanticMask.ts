import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { EditPreview, WorkbenchRecipe } from "../types/api";
import { fetchPreviewSemanticMask } from "./client";

export function usePreviewSemanticMask(
  fittedPhoto: EditPreview | null,
  rendered: { path: string; recipe: WorkbenchRecipe } | null,
  enabled: boolean,
) {
  const pendingRequest = useRef<{ key: string; controller: AbortController } | null>(null);
  const [semanticMask, setSemanticMask] = useState<{ key: string; image: string | null } | null>(null);
  const key = fittedPhoto?.semantic_mask_key;

  const preview = useMemo(() => (
    fittedPhoto && key && semanticMask?.key === key && semanticMask.image
      ? { ...fittedPhoto, semantic_mask: semanticMask.image }
      : fittedPhoto
  ), [fittedPhoto, key, semanticMask]);

  const requestSemanticMask = useCallback(() => {
    if (
      !enabled || !key || !rendered || fittedPhoto?.semantic_mask ||
      semanticMask?.key === key || pendingRequest.current?.key === key
    ) return;
    pendingRequest.current?.controller.abort();
    const controller = new AbortController();
    pendingRequest.current = { key, controller };
    void fetchPreviewSemanticMask(rendered.path, rendered.recipe, key, controller.signal)
      .then(({ semantic_mask }) => {
        if (pendingRequest.current?.controller === controller) {
          setSemanticMask({ key, image: semantic_mask });
        }
      })
      .catch(() => undefined)
      .finally(() => {
        if (pendingRequest.current?.controller === controller) {
          pendingRequest.current = null;
        }
      });
  }, [enabled, fittedPhoto?.semantic_mask, key, rendered, semanticMask?.key]);

  useEffect(() => () => {
    const request = pendingRequest.current;
    if (request && request.key === key) {
      request.controller.abort();
      pendingRequest.current = null;
    }
  }, [key]);

  return { preview, requestSemanticMask };
}
