import type { SessionFaceIdentity } from "../types/api";

type FaceIdentity = Pick<SessionFaceIdentity, "face_index" | "person_id">;

// Neither a reused person ID nor a duplicated detection index identifies a safe destination.
export function uniqueFaces<T extends FaceIdentity>(faces: readonly T[]): T[] {
  const indices = new Set<number>();
  const ids = new Set<string>();
  const duplicateIndices = new Set<number>();
  const duplicateIds = new Set<string>();
  for (const { face_index, person_id } of faces) {
    if (indices.has(face_index)) duplicateIndices.add(face_index);
    if (ids.has(person_id)) duplicateIds.add(person_id);
    indices.add(face_index);
    ids.add(person_id);
  }
  return faces.filter(({ face_index, person_id }) =>
    person_id && !duplicateIndices.has(face_index) && !duplicateIds.has(person_id));
}

/** Compare repeated detections on the very same source image, never two different portraits. */
export function sameSourceFace(current: SessionFaceIdentity, original: SessionFaceIdentity | undefined): boolean {
  if (!original) return false;
  const a = current.box;
  const b = original.box;
  if (!a || !b) return !a && !b;
  // Each center must remain inside the other detection, allowing small rounding differences.
  return Math.abs(a.x + a.width / 2 - b.x - b.width / 2) <= Math.min(a.width, b.width) / 2 &&
    Math.abs(a.y + a.height / 2 - b.y - b.height / 2) <= Math.min(a.height, b.height) / 2;
}
