export interface PhotoSelection {
  paths: readonly string[];
  anchor: string;
}

export interface SelectionModifiers {
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
}

export function changePhotoSelection(
  selection: PhotoSelection | null,
  activePath: string,
  clickedPath: string,
  visiblePaths: readonly string[],
  modifiers: SelectionModifiers,
): PhotoSelection | null {
  const toggle = modifiers.ctrlKey || modifiers.metaKey;
  if (!toggle && !modifiers.shiftKey) return null;
  const clicked = visiblePaths.indexOf(clickedPath);
  if (clicked < 0) return selection;

  const paths = new Set(selection?.paths ?? [activePath]);
  let anchor = clickedPath;
  if (modifiers.shiftKey) {
    const previousAnchor = selection?.anchor ?? activePath;
    const start = visiblePaths.indexOf(previousAnchor);
    if (!toggle) paths.clear();
    if (start < 0) {
      paths.add(clickedPath);
    } else {
      anchor = previousAnchor;
      for (const path of visiblePaths.slice(Math.min(start, clicked), Math.max(start, clicked) + 1)) {
        paths.add(path);
      }
    }
  } else if (paths.has(clickedPath)) {
    paths.delete(clickedPath);
  } else {
    paths.add(clickedPath);
  }

  return { paths: visiblePaths.filter((path) => paths.has(path)), anchor };
}
