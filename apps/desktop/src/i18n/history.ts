import { builtins } from "../services/presetText";
import { formatMessage, hasMessage, locale, messages, type Args, type MessageKey, type Params } from "./index";

export interface HistoryMessage {
  // Older clients still display this snapshot.
  label: string;
  label_key: MessageKey;
  label_params?: Params;
  label_param_keys?: Record<string, MessageKey>;
}

export type HistoryLabel = string | HistoryMessage;
type StoredLabel = Pick<HistoryMessage, "label"> & Partial<HistoryMessage>;

// Slider callbacks also accept text labels from the fixed parameter registry.
// Only resolve those when creating an entry. A saved plain label is always literal.
const labels = new Map<string, Map<string, MessageKey>>();
function parameterKey(label: string) {
  const language = locale();
  let keys = labels.get(language);
  if (!keys) {
    keys = new Map();
    for (const [key, value] of Object.entries(messages[language])) {
      if (!value.includes("{") && hasMessage(key)) keys.set(value, key);
    }
    labels.set(language, keys);
  }
  return keys.get(label);
}

export function historyMessage<K extends MessageKey>(key: K, ...args: Args<K>): HistoryMessage {
  const params: Params | undefined = args[0];
  const label = formatMessage(key, params);
  if (!params) return { label, label_key: key };
  const nested: Record<string, MessageKey> = {};
  for (const [name, value] of Object.entries(params)) {
    if (typeof value !== "string" || !["label", "KNOT_LABELS", "MASK_TYPE_LABEL", "BOOL_OP_LABELS", "localizePresetName"].includes(name)) continue;
    const field = parameterKey(value);
    if (field) nested[name] = field;
  }
  return {
    label, label_key: key, label_params: params,
    ...(Object.keys(nested).length ? { label_param_keys: nested } : {}),
  };
}

export function newHistoryLabel(label: HistoryLabel): HistoryMessage {
  if (typeof label !== "string") return label;
  const key = parameterKey(label);
  return key ? { label, label_key: key } : historyMessage("history.literal", { text: label });
}

// Project histories may come from older clients or contain untrusted remote data.
export function readHistoryLabel(record: Record<string, unknown>, label: string): StoredLabel {
  const key = record.label_key;
  if (typeof key !== "string" || !hasMessage(key)) return { label };
  const params: Params = {};
  const nested: Record<string, MessageKey> = {};
  const presetId = (record.label_params as Params | undefined)?.presetId;
  if (typeof presetId === "string" && Object.hasOwn(builtins, presetId)) params.presetId = presetId;
  for (const [, name] of messages.en[key].matchAll(/\{(\w+)\}/g)) {
    const value = (record.label_params as Params | undefined)?.[name];
    if (value !== null && !["string", "number", "boolean"].includes(typeof value)) return { label };
    params[name] = value;
    const field = (record.label_param_keys as Params | undefined)?.[name];
    if (typeof field === "string" && hasMessage(field)) nested[name] = field;
  }
  return {
    label, label_key: key,
    ...(Object.keys(params).length ? { label_params: params } : {}),
    ...(Object.keys(nested).length ? { label_param_keys: nested } : {}),
  };
}

export function renderHistoryLabel(entry: StoredLabel): string {
  if (!entry.label_key || !hasMessage(entry.label_key)) return entry.label;
  const params = { ...entry.label_params };
  if (typeof params.presetId === "string" && Object.hasOwn(builtins, params.presetId)) {
    params.name = builtins[params.presetId].name;
  }
  for (const [name, key] of Object.entries(entry.label_param_keys ?? {})) {
    if (typeof key === "string" && hasMessage(key)) params[name] = formatMessage(key);
  }
  return formatMessage(entry.label_key, params);
}
